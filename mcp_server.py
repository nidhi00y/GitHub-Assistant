import base64
import binascii
import ctypes
import ctypes.wintypes
import difflib
import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen
from dotenv import load_dotenv

load_dotenv()

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("github-account-connector")
ACCOUNT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9-]+$")
REPOSITORY_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
PAGE_SIZE = 100
MAX_REPOSITORY_PAGES = 100
MAX_FILE_BYTES = 1_000_000
MAX_REPOSITORY_NAME_LENGTH = 100
NAME_SUGGESTION_COUNT = 9
MAX_REMOTE_SEARCH_MATCHES = 200


def _get_default_download_folder() -> Path:
    """Get the Windows Downloads folder, or fall back to the user Downloads directory."""
    if os.name == "nt":
        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_ulong),
                ("Data2", ctypes.c_ushort),
                ("Data3", ctypes.c_ushort),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        folder_id = GUID(
            0x374DE290,
            0x123F,
            0x4565,
            (0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B),
        )
        path_pointer = ctypes.wintypes.LPWSTR()
        result = ctypes.windll.shell32.SHGetKnownFolderPath(
            ctypes.byref(folder_id),
            0,
            None,
            ctypes.byref(path_pointer),
        )
        if result == 0 and path_pointer:
            try:
                return Path(path_pointer.value)
            finally:
                ctypes.windll.ole32.CoTaskMemFree(path_pointer)

    return Path.home() / "Downloads"


def _parse_account_url(account_url: str) -> str:
    parsed_url = urlparse(account_url.strip())
    if (
        parsed_url.scheme != "https"
        or parsed_url.netloc.lower() not in {"github.com", "www.github.com"}
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError("Provide a GitHub account URL, such as https://github.com/username.")

    path_parts = parsed_url.path.strip("/").split("/")
    if len(path_parts) != 1 or not ACCOUNT_NAME_PATTERN.fullmatch(path_parts[0]):
        raise ValueError("Provide a GitHub user account URL, such as https://github.com/username.")

    return path_parts[0]


def _parse_repository_url(repo_url: str) -> tuple[str, str]:
    parsed_url = urlparse(repo_url.strip())
    if (
        parsed_url.scheme != "https"
        or parsed_url.netloc.lower() not in {"github.com", "www.github.com"}
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(
            "Provide a GitHub repository URL, such as https://github.com/owner/repo."
        )

    path_parts = parsed_url.path.strip("/").split("/")
    if len(path_parts) != 2:
        raise ValueError(
            "Provide a GitHub repository URL, such as https://github.com/owner/repo."
        )

    owner, repository = path_parts
    repository = repository.removesuffix(".git")
    if (
        not ACCOUNT_NAME_PATTERN.fullmatch(owner)
        or not REPOSITORY_NAME_PATTERN.fullmatch(repository)
    ):
        raise ValueError("The GitHub repository URL contains an invalid owner or repository.")

    return owner, repository


def _validate_repository_path(path: str) -> str:
    if not path:
        return ""
    if path.startswith("/") or "\\" in path or "\x00" in path:
        raise ValueError("Provide a repository-relative file or directory path.")
    if any(part in {"", ".", ".."} for part in path.split("/")):
        raise ValueError("The repository path cannot contain empty, '.' or '..' segments.")
    return path


def _github_request(
    endpoint: str,
    token: str = "",
    *,
    method: str = "GET",
    body: dict | None = None,
    allow_missing: bool = False,
):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "langgraph-mcp-chatbot",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")

    request = Request(
        f"https://api.github.com{endpoint}",
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=10) as response:
            if response.status == 204:
                return {}
            return json.load(response)
    except HTTPError as error:
        if error.code == 404 and allow_missing:
            return None
        if error.code == 401:
            message = "GitHub rejected GITHUB_TOKEN. Check that the token is valid."
        elif error.code == 403:
            message = "GitHub denied access or rate-limited the request."
        elif error.code == 422:
            message = (
                "GitHub rejected the request. Check file contents, branch permissions, "
                "and pull-request permissions."
            )
        elif error.code == 404:
            message = (
                "GitHub resource was not found or is not accessible. "
                "Check the account, repository, path, and token permissions."
            )
        else:
            message = f"GitHub request failed with HTTP {error.code}."
        raise RuntimeError(message) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach GitHub: {error.reason}") from error


def _github_get(endpoint: str, token: str = "", *, allow_missing: bool = False):
    return _github_request(endpoint, token, allow_missing=allow_missing)


def _repository_context(
    repo_url: str,
    branch: str = "",
) -> tuple[str, str, str, str, str]:
    owner, repository = _parse_repository_url(repo_url)
    token = os.getenv("GITHUB_TOKEN", "")
    repository_endpoint = (
        f"/repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
    )
    repository_info = _github_get(repository_endpoint, token)
    selected_branch = branch.strip() or repository_info.get("default_branch")
    if not selected_branch:
        raise RuntimeError("GitHub did not report a default branch for this repository.")
    if "\x00" in selected_branch:
        raise ValueError("The branch name is invalid.")
    return owner, repository, token, repository_endpoint, selected_branch


def _read_github_file(
    repository_endpoint: str,
    path: str,
    branch: str,
    token: str,
) -> tuple[bytes, dict]:
    repository_path = _validate_repository_path(path)
    if not repository_path:
        raise ValueError("Provide a repository-relative file path.")

    endpoint = (
        f"{repository_endpoint}/contents/{quote(repository_path, safe='/')}?"
        f"{urlencode({'ref': branch})}"
    )
    payload = _github_get(endpoint, token)
    if not isinstance(payload, dict) or payload.get("type") != "file":
        raise ValueError(f"{repository_path} is not a regular file.")
    if payload.get("size", 0) > MAX_FILE_BYTES:
        raise ValueError(f"Files larger than {MAX_FILE_BYTES} bytes are not returned.")
    if payload.get("encoding") != "base64":
        raise ValueError("GitHub did not return this file as Base64-encoded text.")

    encoded_content = payload.get("content")
    if not isinstance(encoded_content, str):
        raise RuntimeError(f"GitHub did not include the contents of {repository_path}.")
    try:
        content = base64.b64decode(
            "".join(encoded_content.split()),
            validate=True,
        )
    except binascii.Error as error:
        raise ValueError(f"{repository_path} has invalid Base64 content.") from error
    return content, payload


def _read_github_text_file(
    repository_endpoint: str,
    path: str,
    branch: str,
    token: str,
) -> tuple[str, dict]:
    content, payload = _read_github_file(
        repository_endpoint,
        path,
        branch,
        token,
    )
    try:
        return content.decode("utf-8"), payload
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not valid UTF-8 text.") from error


def _create_repository_branch(
    repository_endpoint: str,
    token: str,
    branch_label: str,
    base_branch: str,
) -> str:
    default_ref = _github_get(
        f"{repository_endpoint}/git/ref/heads/{quote(base_branch, safe='/')}",
        token,
    )
    base_sha = default_ref.get("object", {}).get("sha")
    if not base_sha:
        raise RuntimeError("GitHub did not return the base branch commit SHA.")

    branch_name = (
        f"copilot/{branch_label}-{uuid.uuid4().hex[:8]}"
    )
    _github_request(
        f"{repository_endpoint}/git/refs",
        token,
        method="POST",
        body={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
    )
    return branch_name


def _open_repository_pull_request(
    repository_endpoint: str,
    token: str,
    branch_name: str,
    base_branch: str,
    title: str,
    body: str,
) -> dict:
    return _github_request(
        f"{repository_endpoint}/pulls",
        token,
        method="POST",
        body={
            "title": title[:200],
            "head": branch_name,
            "base": base_branch,
            "body": body,
        },
    )


def _repository_tree(
    repository_endpoint: str,
    token: str,
    branch: str,
) -> list[dict]:
    branch_ref = _github_get(
        f"{repository_endpoint}/git/ref/heads/{quote(branch, safe='/')}",
        token,
    )
    commit_sha = branch_ref.get("object", {}).get("sha")
    if not commit_sha:
        raise RuntimeError(f"GitHub did not return a commit SHA for branch '{branch}'.")

    commit = _github_get(
        f"{repository_endpoint}/git/commits/{quote(commit_sha, safe='')}",
        token,
    )
    tree_sha = commit.get("tree", {}).get("sha")
    if not tree_sha:
        raise RuntimeError(f"GitHub did not return the tree SHA for branch '{branch}'.")

    tree_data = _github_get(
        f"{repository_endpoint}/git/trees/{quote(tree_sha, safe='')}?recursive=1",
        token,
    )
    if tree_data.get("truncated"):
        raise RuntimeError(
            "GitHub truncated this repository tree; refusing to return incomplete search results."
        )
    tree = tree_data.get("tree")
    if not isinstance(tree, list):
        raise RuntimeError("GitHub did not return the repository file tree.")
    return tree


def _search_github_repository(
    repository_endpoint: str,
    token: str,
    branch: str,
    expression: re.Pattern[str],
    file_extensions: str,
) -> tuple[list[str], int, int]:
    extensions = {
        extension.strip().casefold()
        if extension.strip().startswith(".")
        else f".{extension.strip().casefold()}"
        for extension in file_extensions.split(",")
        if extension.strip()
    }
    tree = _repository_tree(repository_endpoint, token, branch)
    matches = []
    total_matches = 0
    skipped_files = 0

    for item in tree:
        path = item.get("path", "")
        if item.get("type") != "blob" or (
            extensions and Path(path).suffix.casefold() not in extensions
        ):
            continue
        if item.get("size", 0) > MAX_FILE_BYTES:
            skipped_files += 1
            continue

        blob = _github_get(
            f"{repository_endpoint}/git/blobs/{quote(item['sha'], safe='')}",
            token,
        )
        if blob.get("encoding") != "base64" or not isinstance(blob.get("content"), str):
            skipped_files += 1
            continue
        try:
            source = base64.b64decode(
                "".join(blob["content"].split()),
                validate=True,
            ).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            skipped_files += 1
            continue

        for line_number, line in enumerate(source.splitlines(), start=1):
            for match in expression.finditer(line):
                total_matches += 1
                if len(matches) < MAX_REMOTE_SEARCH_MATCHES:
                    matches.append(
                        f"{path}:{line_number}:{match.start() + 1}: {line.strip()}"
                    )

    return matches, total_matches, skipped_files


def _authenticated_login(token: str) -> str:
    authenticated_user = _github_get("/user", token)
    return authenticated_user["login"]


def _verify_account_access(username: str, token: str) -> dict:
    account = _github_get(f"/users/{quote(username, safe='')}", token)
    if account.get("type") != "User":
        raise ValueError("This tool currently supports GitHub user accounts, not organizations.")

    if token:
        authenticated_login = _authenticated_login(token)
        if authenticated_login.casefold() != account["login"].casefold():
            raise ValueError(
                f"GITHUB_TOKEN is authenticated as @{authenticated_login}, "
                f"not @{account['login']}."
            )

    return account


@mcp.tool()
def connect_github_account(account_url: str) -> str:
    """Verify access to a GitHub user account URL.

    Set GITHUB_TOKEN to authenticate as that account and access private repositories.
    """
    username = _parse_account_url(account_url)
    token = os.getenv("GITHUB_TOKEN", "")
    account = _verify_account_access(username, token)

    if token:
        return f"Connected to GitHub account @{account['login']} (authenticated)."
    return (
        f"Connected to public GitHub account @{account['login']}. "
        "Set GITHUB_TOKEN to access private repositories."
    )


@mcp.tool()
def list_github_repositories(account_url: str) -> str:
    """List repositories owned by a GitHub user account URL.

    Set GITHUB_TOKEN to authenticate as that account and include its private repositories.
    """
    username = _parse_account_url(account_url)
    token = os.getenv("GITHUB_TOKEN", "")
    account = _verify_account_access(username, token)
    account_login = account["login"]

    repositories = []
    for page in range(1, MAX_REPOSITORY_PAGES + 1):
        if token:
            endpoint = "/user/repos?" + urlencode(
                {
                    "affiliation": "owner",
                    "per_page": PAGE_SIZE,
                    "page": page,
                }
            )
        else:
            endpoint = (
                f"/users/{quote(account_login, safe='')}/repos?"
                + urlencode(
                    {
                        "type": "owner",
                        "per_page": PAGE_SIZE,
                        "page": page,
                    }
                )
            )

        page_repositories = _github_get(endpoint, token)
        repositories.extend(page_repositories)
        if len(page_repositories) < PAGE_SIZE:
            break
    else:
        raise RuntimeError(
            f"Repository listing exceeded {MAX_REPOSITORY_PAGES * PAGE_SIZE} repositories."
        )

    if not repositories:
        return f"No repositories found for @{account_login}."

    listing = "\n".join(
        f"- {repository['name']}: {repository['html_url']}"
        for repository in repositories
    )
    return f"Repositories for @{account_login} ({len(repositories)}):\n{listing}"


@mcp.tool()
def create_github_repository(
    repository_name: str,
    description: str = "",
    private: bool = True,
) -> str:
    """Create a GitHub repository initialized with a README.

    Requires GITHUB_TOKEN for the authenticated account. Private is the default.
    If the requested name is taken, returns available numbered alternatives
    without creating a repository.
    """
    name = repository_name.strip()
    if (
        not name
        or len(name) > MAX_REPOSITORY_NAME_LENGTH
        or not REPOSITORY_NAME_PATTERN.fullmatch(name)
        or name.endswith(".")
    ):
        raise ValueError(
            "Repository names must be 1-100 characters containing only letters, "
            "numbers, hyphens, underscores, or periods, and cannot end with a period."
        )

    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with permission to create repositories.")

    login = _authenticated_login(token)
    account_endpoint = f"/repos/{quote(login, safe='')}/"
    name_is_taken = _github_get(
        account_endpoint + quote(name, safe=""),
        token,
        allow_missing=True,
    ) is not None
    if name_is_taken:
        available_names = []
        for suffix in range(2, NAME_SUGGESTION_COUNT + 2):
            candidate = f"{name}-{suffix}"
            if len(candidate) > MAX_REPOSITORY_NAME_LENGTH:
                continue
            candidate_is_taken = _github_get(
                account_endpoint + quote(candidate, safe=""),
                token,
                allow_missing=True,
            ) is not None
            if not candidate_is_taken:
                available_names.append(candidate)

        if not available_names:
            return (
                f"The name '{name}' is unavailable, and no available numbered "
                "alternatives were found. Try another name."
            )

        suggestions = "\n".join(f"- {candidate}" for candidate in available_names)
        return (
            f"The name '{name}' is already taken. No repository was created. "
            "These numbered alternatives appear available:\n"
            f"{suggestions}\nChoose one to create it."
        )

    repository = _github_request(
        "/user/repos",
        token,
        method="POST",
        body={
            "name": name,
            "description": description.strip(),
            "private": private,
            "auto_init": True,
        },
    )
    visibility = "private" if repository.get("private", private) else "public"
    return (
        f"Created {visibility} repository {repository['full_name']} "
        f"with a README: {repository['html_url']}"
    )


@mcp.tool()
def update_github_repository(
    repo_url: str,
    name: str | None = None,
    description: str | None = None,
    homepage: str | None = None,
    visibility: str | None = None,
) -> str:
    """Update repository name, description, homepage, or visibility.

    Requires GITHUB_TOKEN authenticated as the repository owner. Visibility
    must be "public" or "private". Only supplied fields are changed.
    """
    owner, repository = _parse_repository_url(repo_url)
    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with permission to update repositories.")

    authenticated_login = _authenticated_login(token)
    if owner.casefold() != authenticated_login.casefold():
        raise ValueError(
            "For safety, this tool only updates repositories owned by the "
            f"authenticated account @{authenticated_login}."
        )

    body: dict[str, object] = {}

    if name is not None:
        new_name = name.strip()
        if (
            not new_name
            or len(new_name) > MAX_REPOSITORY_NAME_LENGTH
            or not REPOSITORY_NAME_PATTERN.fullmatch(new_name)
            or new_name.endswith(".")
        ):
            raise ValueError(
                "Repository names must be 1-100 characters containing only letters, "
                "numbers, hyphens, underscores, or periods, and cannot end with a period."
            )
        body["name"] = new_name

    if description is not None:
        body["description"] = description.strip()

    if homepage is not None:
        homepage_value = homepage.strip()
        if homepage_value:
            parsed_homepage = urlparse(homepage_value)
            if parsed_homepage.scheme not in {"http", "https"} or not parsed_homepage.netloc:
                raise ValueError("Homepage must be a valid HTTP or HTTPS URL.")
        body["homepage"] = homepage_value

    if visibility is not None:
        normalized_visibility = visibility.strip().lower()
        if normalized_visibility not in {"public", "private"}:
            raise ValueError("Visibility must be either 'public' or 'private'.")
        body["visibility"] = normalized_visibility

    if not body:
        raise ValueError("Provide at least one repository detail or visibility to update.")

    owner_path = quote(owner, safe="")
    repository_path = quote(repository, safe="")
    repository_endpoint = f"/repos/{owner_path}/{repository_path}"
    updated = _github_request(repository_endpoint, token, method="PATCH", body=body)

    updated_name = updated.get("name", repository)
    updated_visibility = updated.get("visibility") or (
        "private" if updated.get("private") else "public"
    )
    updated_url = updated.get("html_url", f"https://github.com/{owner}/{updated_name}")
    return (
        f"Updated repository {owner}/{updated_name} "
        f"(visibility: {updated_visibility}): {updated_url}"
    )


@mcp.tool()
def fork_github_repository(
    repo_url: str,
    fork_name: str = "",
) -> str:
    """Create a fork of a GitHub repository in the authenticated user's account.

    Requires GITHUB_TOKEN. An optional fork_name can customize the fork name.
    """
    source_owner, source_repository = _parse_repository_url(repo_url)
    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with permission to fork repositories.")

    authenticated_login = _authenticated_login(token)
    body: dict[str, object] = {}
    if fork_name.strip():
        name = fork_name.strip()
        if (
            len(name) > MAX_REPOSITORY_NAME_LENGTH
            or not REPOSITORY_NAME_PATTERN.fullmatch(name)
            or name.endswith(".")
        ):
            raise ValueError(
                "Fork names must be 1-100 characters containing only letters, "
                "numbers, hyphens, underscores, or periods, and cannot end with a period."
            )
        body["name"] = name

    source_owner_path = quote(source_owner, safe="")
    source_repository_path = quote(source_repository, safe="")
    fork = _github_request(
        f"/repos/{source_owner_path}/{source_repository_path}/forks",
        token,
        method="POST",
        body=body,
    )
    fork_full_name = fork.get("full_name", "")
    fork_url = fork.get("html_url", "")
    return (
        f"Forked {source_owner}/{source_repository} to "
        f"@{authenticated_login}/{fork_full_name.rsplit('/', 1)[-1] if fork_full_name else fork_name or source_repository}: "
        f"{fork_url}"
    )


@mcp.tool()
def rename_repository_file(
    repo_url: str,
    file_path: str,
    new_name: str,
    change_summary: str = "",
) -> str:
    """Rename a file in a GitHub repository and open a pull request.

    Requires a token authenticated as the repository owner with contents and
    pull-request write permissions. The source and target must be repository-
    relative paths, and the target cannot already exist.
    """
    owner, repository, token, repository_endpoint, base_branch = _repository_context(repo_url)
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with repository contents and pull-request write access.")
    authenticated_login = _authenticated_login(token)
    if owner.casefold() != authenticated_login.casefold():
        raise ValueError(
            "For safety, this tool only changes repositories owned by the "
            f"authenticated account @{authenticated_login}."
        )

    source_path = _validate_repository_path(file_path)
    if not source_path:
        raise ValueError("Provide a repository-relative source file path.")
    name = new_name.strip()
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("Provide a new file name without directory components.")
    target_path = source_path.rsplit("/", 1)[0] + "/" + name if "/" in source_path else name
    target_path = _validate_repository_path(target_path)
    if target_path == source_path:
        raise ValueError("The new name matches the existing file name.")
    content, source_info = _read_github_file(
        repository_endpoint,
        source_path,
        base_branch,
        token,
    )

    target_endpoint = (
        f"{repository_endpoint}/contents/{quote(target_path, safe='/')}"
    )
    existing_target = _github_get(
        target_endpoint + "?" + urlencode({"ref": base_branch}),
        token,
        allow_missing=True,
    )
    if existing_target is not None:
        raise FileExistsError(f"Cannot rename because {target_path} already exists.")
    branch_name = _create_repository_branch(
        repository_endpoint,
        token,
        "rename-file",
        base_branch,
    )

    try:
        _github_request(
            target_endpoint,
            token,
            method="PUT",
            body={
                "message": f"Rename {source_path} to {name}",
                "content": base64.b64encode(content).decode("ascii"),
                "branch": branch_name,
            },
        )
        _github_request(
            f"{repository_endpoint}/contents/{quote(source_path, safe='/')}",
            token,
            method="DELETE",
            body={
                "message": f"Remove old path {source_path}",
                "sha": source_info["sha"],
                "branch": branch_name,
            },
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"Branch '{branch_name}' may contain an incomplete rename: {error}"
        ) from error

    summary = " ".join(change_summary.split()) or f"Rename {source_path} to {target_path}"
    try:
        pull_request = _open_repository_pull_request(
            repository_endpoint,
            token,
            branch_name,
            base_branch,
            summary,
            f"Renames `{source_path}` to `{target_path}`.",
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"Rename is on branch '{branch_name}', but pull-request creation failed: {error}"
        ) from error
    return (
        f"Opened pull request #{pull_request['number']} to rename "
        f"{owner}/{repository}/{source_path} to {target_path}: {pull_request['html_url']}"
    )


@mcp.tool()
def move_repository_file(
    repo_url: str,
    file_path: str,
    destination_path: str,
    change_summary: str = "",
) -> str:
    """Move a file in a GitHub repository and open a pull request.

    The destination may be a repository-relative file path or an existing
    repository directory. Existing target files are never overwritten.
    """
    owner, repository, token, repository_endpoint, base_branch = _repository_context(repo_url)
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with repository contents and pull-request write access.")
    authenticated_login = _authenticated_login(token)
    if owner.casefold() != authenticated_login.casefold():
        raise ValueError(
            "For safety, this tool only changes repositories owned by the "
            f"authenticated account @{authenticated_login}."
        )

    source_path = _validate_repository_path(file_path)
    if not source_path:
        raise ValueError("Provide a repository-relative source file path.")
    destination = _validate_repository_path(destination_path)
    if not destination:
        raise ValueError("Provide a repository-relative destination path.")
    content, source_info = _read_github_file(
        repository_endpoint,
        source_path,
        base_branch,
        token,
    )

    destination_endpoint = (
        f"{repository_endpoint}/contents/{quote(destination, safe='/')}?"
        f"{urlencode({'ref': base_branch})}"
    )
    destination_info = _github_get(
        destination_endpoint,
        token,
        allow_missing=True,
    )
    if isinstance(destination_info, list):
        target_path = f"{destination}/{source_path.rsplit('/', 1)[-1]}"
    elif destination_info is not None:
        raise FileExistsError(f"Cannot move because {destination} already exists.")
    else:
        target_path = destination
        parent_path = target_path.rsplit("/", 1)[0] if "/" in target_path else ""
        if parent_path:
            parent_info = _github_get(
                f"{repository_endpoint}/contents/{quote(parent_path, safe='/')}?"
                f"{urlencode({'ref': base_branch})}",
                token,
            )
            if not isinstance(parent_info, list):
                raise ValueError("The destination parent must be an existing repository directory.")

    target_path = _validate_repository_path(target_path)
    if source_path == target_path:
        raise ValueError("The source and destination are the same file.")
    existing_target = _github_get(
        f"{repository_endpoint}/contents/{quote(target_path, safe='/')}?"
        f"{urlencode({'ref': base_branch})}",
        token,
        allow_missing=True,
    )
    if existing_target is not None:
        raise FileExistsError(f"Cannot move because {target_path} already exists.")
    branch_name = _create_repository_branch(
        repository_endpoint,
        token,
        "move-file",
        base_branch,
    )
    target_endpoint = (
        f"{repository_endpoint}/contents/{quote(target_path, safe='/')}"
    )

    try:
        _github_request(
            target_endpoint,
            token,
            method="PUT",
            body={
                "message": f"Move {source_path} to {target_path}",
                "content": base64.b64encode(content).decode("ascii"),
                "branch": branch_name,
            },
        )
        _github_request(
            f"{repository_endpoint}/contents/{quote(source_path, safe='/')}",
            token,
            method="DELETE",
            body={
                "message": f"Remove old path {source_path}",
                "sha": source_info["sha"],
                "branch": branch_name,
            },
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"Branch '{branch_name}' may contain an incomplete move: {error}"
        ) from error

    summary = " ".join(change_summary.split()) or f"Move {source_path} to {target_path}"
    try:
        pull_request = _open_repository_pull_request(
            repository_endpoint,
            token,
            branch_name,
            base_branch,
            summary,
            f"Moves `{source_path}` to `{target_path}`.",
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"Move is on branch '{branch_name}', but pull-request creation failed: {error}"
        ) from error
    return (
        f"Opened pull request #{pull_request['number']} to move "
        f"{owner}/{repository}/{source_path} to {target_path}: {pull_request['html_url']}"
    )


@mcp.tool()
def search_repository_code(
    repo_url: str,
    pattern: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Find regex matches in source files on GitHub.

    Optionally restrict files with comma-separated extensions, for example ".js,.ts".
    Searches the specified branch or the repository's default branch.
    """
    if not pattern:
        raise ValueError("Provide a regular-expression pattern to search for.")
    try:
        expression = re.compile(pattern, re.IGNORECASE)
    except re.error as error:
        raise ValueError(f"Invalid regular-expression pattern: {error}") from error

    owner, repository, token, repository_endpoint, selected_branch = _repository_context(
        repo_url,
        branch,
    )
    matches, total_matches, skipped_files = _search_github_repository(
        repository_endpoint,
        token,
        selected_branch,
        expression,
        file_extensions,
    )
    if not total_matches:
        result = f"No code matches found for pattern {pattern!r} in {owner}/{repository}."
    else:
        result = "\n".join(matches)
        if total_matches > len(matches):
            result += f"\nResults limited to the first {len(matches)} of {total_matches} matches."
    if skipped_files:
        result += f"\nSkipped {skipped_files} files that were oversized or not UTF-8 text."
    return result


@mcp.tool()
def search_repository_text(
    repo_url: str,
    text: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Find literal text occurrences in files on GitHub.

    Optionally restrict files with comma-separated extensions.
    Searches the specified branch or the repository's default branch.
    """
    if not text:
        raise ValueError("Provide non-empty text to search for.")

    owner, repository, token, repository_endpoint, selected_branch = _repository_context(
        repo_url,
        branch,
    )
    matches, total_matches, skipped_files = _search_github_repository(
        repository_endpoint,
        token,
        selected_branch,
        re.compile(re.escape(text), re.IGNORECASE),
        file_extensions,
    )
    if not total_matches:
        result = f"No occurrences found for {text!r} in {owner}/{repository}."
    else:
        result = "\n".join(matches)
        if total_matches > len(matches):
            result += f"\nResults limited to the first {len(matches)} of {total_matches} occurrences."
    if skipped_files:
        result += f"\nSkipped {skipped_files} files that were oversized or not UTF-8 text."
    return result


@mcp.tool()
def compare_repository_files(
    repo_url: str,
    first_file: str,
    second_file: str,
    branch: str = "",
) -> str:
    """Show a unified diff between two UTF-8 text files in a GitHub repository."""
    owner, repository, token, repository_endpoint, selected_branch = _repository_context(
        repo_url,
        branch,
    )
    first_content, _ = _read_github_text_file(
        repository_endpoint,
        first_file,
        selected_branch,
        token,
    )
    second_content, _ = _read_github_text_file(
        repository_endpoint,
        second_file,
        selected_branch,
        token,
    )

    diff = "".join(
        difflib.unified_diff(
            first_content.splitlines(keepends=True),
            second_content.splitlines(keepends=True),
            fromfile=first_file,
            tofile=second_file,
        )
    )
    return diff or f"The files in {owner}/{repository} are identical."


@mcp.tool()
def clone_github_repository(
    repo_url: str,
    destination: str = "",
) -> str:
    """Clone a GitHub repository into a local destination.

    Requires Git to be installed. If destination is omitted, the repository is
    cloned into the PC's default Downloads folder. Set GITHUB_TOKEN to clone
    private repositories accessible to the authenticated account.
    """
    owner, repository = _parse_repository_url(repo_url)
    token = os.getenv("GITHUB_TOKEN", "")
    workspace = Path(__file__).resolve().parent

    if destination.strip():
        destination_path = Path(destination.strip())
        if destination_path.is_absolute():
            target = destination_path.resolve()
        else:
            target = (workspace / destination_path).resolve()
    else:
        target = (_get_default_download_folder() / repository).resolve()

    if target == Path(target.anchor):
        raise ValueError("Destination cannot be a filesystem root.")
    if target.exists():
        raise ValueError(f"Destination already exists: {target}")

    clone_url = f"https://github.com/{owner}/{repository}.git"
    target.parent.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    if token:
        environment["GIT_CONFIG_COUNT"] = "1"
        environment["GIT_CONFIG_KEY_0"] = "http.extraheader"
        environment["GIT_CONFIG_VALUE_0"] = f"Authorization: Bearer {token}"

    try:
        completed = subprocess.run(
            ["git", "clone", clone_url, str(target)],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Git is not installed or is not available on PATH.") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Repository clone timed out after 120 seconds.") from error

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(detail or "Git failed to clone the repository.")

    return f"Cloned {owner}/{repository} to {target}"


@mcp.tool()
def delete_github_repository(repo_url: str, confirmation: str) -> str:
    """Permanently delete a GitHub repository.

    Requires GITHUB_TOKEN authenticated as the repository owner with delete
    repository permission. The confirmation must exactly match "owner/repository".
    This action is irreversible; call it only after the user explicitly requests
    and confirms deletion of this exact repository.
    """
    owner, repository = _parse_repository_url(repo_url)
    full_name = f"{owner}/{repository}"
    if confirmation.strip() != full_name:
        raise ValueError(
            f"Deletion cancelled. confirmation must exactly match '{full_name}'."
        )

    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with permission to delete repositories.")

    authenticated_login = _authenticated_login(token)
    if owner.casefold() != authenticated_login.casefold():
        raise ValueError(
            "For safety, this tool only deletes repositories owned by the "
            f"authenticated account @{authenticated_login}."
        )

    owner_path = quote(owner, safe="")
    repository_path = quote(repository, safe="")
    repository_endpoint = f"/repos/{owner_path}/{repository_path}"

    repository_info = _github_get(repository_endpoint, token)
    if not isinstance(repository_info, dict):
        raise RuntimeError("GitHub did not return repository details.")

    _github_request(repository_endpoint, token, method="DELETE")
    return f"Permanently deleted GitHub repository {full_name}."


@mcp.tool()
def browse_github_repository(repo_url: str, path: str = "") -> str:
    """Browse a repository or read one text file from it.

    Omit path or provide a directory path to list its contents. Provide a file
    path relative to the repository root to return that file's source text.
    """
    owner, repository = _parse_repository_url(repo_url)
    repository_path = _validate_repository_path(path)
    endpoint = (
        f"/repos/{quote(owner, safe='')}/{quote(repository, safe='')}/contents"
    )
    if repository_path:
        endpoint += "/" + quote(repository_path, safe="/")

    payload = _github_get(endpoint, os.getenv("GITHUB_TOKEN", ""))
    if isinstance(payload, list):
        if not payload:
            return f"No files or folders found at {repository_path or '/'}."

        entries = "\n".join(
            f"- [{'folder' if item['type'] == 'dir' else 'file'}] {item['path']}"
            for item in payload
        )
        return (
            f"Contents of {owner}/{repository}/{repository_path}:\n{entries}\n"
            "Pass a file path to read its source."
        )

    if payload.get("type") != "file":
        raise ValueError("The requested path is not a regular text file.")
    if payload.get("size", 0) > MAX_FILE_BYTES:
        raise ValueError(f"Files larger than {MAX_FILE_BYTES} bytes are not returned.")
    if payload.get("encoding") != "base64":
        raise ValueError("GitHub did not return this file as text.")

    encoded_content = payload.get("content")
    if not isinstance(encoded_content, str):
        raise RuntimeError("GitHub did not include this file's content.")

    try:
        content_bytes = base64.b64decode(
            "".join(encoded_content.split()),
            validate=True,
        )
    except binascii.Error as error:
        raise ValueError("GitHub returned invalid Base64 for this file.") from error

    try:
        source = content_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("The requested file is not valid UTF-8 text.") from error

    return f"Source file: {owner}/{repository}/{payload['path']}\n{source}"


@mcp.tool()
def create_or_update_github_file(
    repo_url: str,
    file_path: str,
    content: str,
    change_summary: str,
) -> str:
    """Create or update one repository text file and open a pull request.

    Requires GITHUB_TOKEN authenticated as the repository owner, with contents
    and pull-request write permissions. Only call after the user requested and
    approved the target repository, file path, and change.
    """
    owner, repository = _parse_repository_url(repo_url)
    repository_path = _validate_repository_path(file_path)
    if not repository_path:
        raise ValueError("Provide a repository-relative file path.")

    summary = " ".join(change_summary.split())
    if not summary:
        raise ValueError("Provide a short summary of the requested change.")

    content_bytes = content.encode("utf-8")
    if len(content_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"Files larger than {MAX_FILE_BYTES} bytes are not written.")

    token = os.getenv("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("Set GITHUB_TOKEN with repository contents and pull-request write access.")

    authenticated_login = _authenticated_login(token)
    if owner.casefold() != authenticated_login.casefold():
        raise ValueError(
            "For safety, this tool only writes to repositories owned by the "
            f"authenticated account @{authenticated_login}."
        )

    owner_path = quote(owner, safe="")
    repository_path_url = quote(repository, safe="")
    repository_api_path = f"/repos/{owner_path}/{repository_path_url}"
    repository_info = _github_get(repository_api_path, token)
    default_branch = repository_info.get("default_branch")
    if not default_branch:
        raise RuntimeError("GitHub did not report a default branch for this repository.")

    encoded_file_path = quote(repository_path, safe="/")
    contents_endpoint = f"{repository_api_path}/contents/{encoded_file_path}"
    existing_file = _github_get(
        contents_endpoint + "?" + urlencode({"ref": default_branch}),
        token,
        allow_missing=True,
    )
    if isinstance(existing_file, list):
        raise ValueError("The requested file path points to a directory.")
    if existing_file and existing_file.get("type") != "file":
        raise ValueError("The requested path is not a regular file.")

    default_ref = _github_get(
        f"{repository_api_path}/git/ref/heads/{quote(default_branch, safe='/')}",
        token,
    )
    base_sha = default_ref.get("object", {}).get("sha")
    if not base_sha:
        raise RuntimeError("GitHub did not return the default branch commit SHA.")

    file_name = repository_path.rsplit("/", 1)[-1]
    branch_label = re.sub(r"[^A-Za-z0-9._-]+", "-", file_name).strip(".-")[:48]
    branch_name = f"copilot/update-{branch_label or 'file'}-{uuid.uuid4().hex[:8]}"
    _github_request(
        f"{repository_api_path}/git/refs",
        token,
        method="POST",
        body={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
    )

    file_update = {
        "message": summary[:200],
        "content": base64.b64encode(content_bytes).decode("ascii"),
        "branch": branch_name,
    }
    if existing_file:
        file_update["sha"] = existing_file["sha"]

    try:
        _github_request(
            contents_endpoint,
            token,
            method="PUT",
            body=file_update,
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"Branch '{branch_name}' was created, but the file update failed: {error}"
        ) from error

    try:
        pull_request = _github_request(
            f"{repository_api_path}/pulls",
            token,
            method="POST",
            body={
                "title": summary[:200],
                "head": branch_name,
                "base": default_branch,
                "body": f"Updates `{repository_path}`.\n\n{summary}",
            },
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"File updated on branch '{branch_name}', but pull-request creation failed: {error}"
        ) from error

    return (
        f"Created pull request #{pull_request['number']} for "
        f"{owner}/{repository}/{repository_path}: {pull_request['html_url']}"
    )


if __name__ == "__main__":
    mcp.settings.host = os.getenv("MCP_HOST", "127.0.0.1")
    mcp.settings.port = int(os.getenv("MCP_PORT", "8080"))
    mcp.run(transport="streamable-http")
