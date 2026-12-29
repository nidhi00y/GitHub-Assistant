import asyncio
import os

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8080/mcp")


async def _call_mcp_tool(tool_name: str, arguments: dict[str, object]) -> str:
    async with httpx.AsyncClient(
        headers={"Accept": "application/json, text/event-stream"},
        timeout=httpx.Timeout(30, read=300),
    ) as http_client:
        async with streamable_http_client(
            MCP_SERVER_URL,
            http_client=http_client,
        ) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

    result_text = "\n".join(
        item.text for item in result.content if hasattr(item, "text")
    )
    if result.isError:
        raise RuntimeError(result_text or "The MCP server reported a tool error.")
    if not result_text:
        raise RuntimeError("The MCP tool returned no text result.")

    return result_text


def call_connect_github_account(account_url: str) -> str:
    """Call the GitHub account connection tool through the MCP server."""
    return asyncio.run(
        _call_mcp_tool(
            "connect_github_account",
            {"account_url": account_url},
        )
    )


def call_list_github_repositories(account_url: str) -> str:
    """Call the GitHub account repository listing tool through the MCP server."""
    return asyncio.run(
        _call_mcp_tool(
            "list_github_repositories",
            {"account_url": account_url},
        )
    )


def call_create_github_repository(
    repository_name: str,
    description: str = "",
    private: bool = True,
) -> str:
    """Create an initialized GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "create_github_repository",
            {
                "repository_name": repository_name,
                "description": description,
                "private": private,
            },
        )
    )


def call_delete_github_repository(repo_url: str, confirmation: str) -> str:
    """Permanently delete a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "delete_github_repository",
            {
                "repo_url": repo_url,
                "confirmation": confirmation,
            },
        )
    )


def call_update_github_repository(
    repo_url: str,
    name: str | None = None,
    description: str | None = None,
    homepage: str | None = None,
    visibility: str | None = None,
) -> str:
    """Update GitHub repository details through MCP."""
    arguments: dict[str, object] = {"repo_url": repo_url}
    if name is not None:
        arguments["name"] = name
    if description is not None:
        arguments["description"] = description
    if homepage is not None:
        arguments["homepage"] = homepage
    if visibility is not None:
        arguments["visibility"] = visibility

    return asyncio.run(
        _call_mcp_tool(
            "update_github_repository",
            arguments,
        )
    )


def call_fork_github_repository(repo_url: str, fork_name: str = "") -> str:
    """Fork a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "fork_github_repository",
            {
                "repo_url": repo_url,
                "fork_name": fork_name,
            },
        )
    )


def call_clone_github_repository(repo_url: str, destination: str = "") -> str:
    """Clone a GitHub repository into the workspace through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "clone_github_repository",
            {
                "repo_url": repo_url,
                "destination": destination,
            },
        )
    )


def call_rename_repository_file(
    repo_url: str,
    file_path: str,
    new_name: str,
    change_summary: str = "",
) -> str:
    """Rename a file in a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "rename_repository_file",
            {
                "repo_url": repo_url,
                "file_path": file_path,
                "new_name": new_name,
                "change_summary": change_summary,
            },
        )
    )


def call_move_repository_file(
    repo_url: str,
    file_path: str,
    destination_path: str,
    change_summary: str = "",
) -> str:
    """Move a file in a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "move_repository_file",
            {
                "repo_url": repo_url,
                "file_path": file_path,
                "destination_path": destination_path,
                "change_summary": change_summary,
            },
        )
    )


def call_search_repository_code(
    repo_url: str,
    pattern: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Search GitHub repository source code through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "search_repository_code",
            {
                "repo_url": repo_url,
                "pattern": pattern,
                "file_extensions": file_extensions,
                "branch": branch,
            },
        )
    )


def call_search_repository_text(
    repo_url: str,
    text: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Search literal text in a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "search_repository_text",
            {
                "repo_url": repo_url,
                "text": text,
                "file_extensions": file_extensions,
                "branch": branch,
            },
        )
    )


def call_compare_repository_files(
    repo_url: str,
    first_file: str,
    second_file: str,
    branch: str = "",
) -> str:
    """Compare two files in a GitHub repository through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "compare_repository_files",
            {
                "repo_url": repo_url,
                "first_file": first_file,
                "second_file": second_file,
                "branch": branch,
            },
        )
    )


def call_browse_github_repository(repo_url: str, path: str = "") -> str:
    """Browse a GitHub repository or retrieve one text file through MCP."""
    return asyncio.run(
        _call_mcp_tool(
            "browse_github_repository",
            {"repo_url": repo_url, "path": path},
        )
    )


def call_create_or_update_github_file(
    repo_url: str,
    file_path: str,
    content: str,
    change_summary: str,
) -> str:
    """Create or update one GitHub file through a branch-and-PR workflow."""
    return asyncio.run(
        _call_mcp_tool(
            "create_or_update_github_file",
            {
                "repo_url": repo_url,
                "file_path": file_path,
                "content": content,
                "change_summary": change_summary,
            },
        )
    )
