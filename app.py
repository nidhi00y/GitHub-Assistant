
import argparse
import json
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from rich.console import Console
from rich.markdown import Markdown

from mcp_client import (
    call_browse_github_repository,
    call_connect_github_account,
    call_create_github_repository,
    call_delete_github_repository,
    call_update_github_repository,
    call_fork_github_repository,
    call_clone_github_repository,
    call_create_or_update_github_file,
    call_list_github_repositories,
    call_rename_repository_file,
    call_move_repository_file,
    call_search_repository_code,
    call_search_repository_text,
    call_compare_repository_files,
)

load_dotenv()
console = Console()
MAX_CHAT_REQUEST_BYTES = 1_000_000


@tool
def connect_github_account(account_url: str) -> str:
    """Connect to a GitHub user account using its profile URL."""
    return call_connect_github_account(account_url)


@tool
def list_github_repositories(account_url: str) -> str:
    """List repositories owned by a GitHub user account using its profile URL."""
    return call_list_github_repositories(account_url)


@tool
def create_github_repository(
    repository_name: str,
    description: str = "",
    private: bool = True,
) -> str:
    """Create a GitHub repository with a README; defaults to private."""
    return call_create_github_repository(repository_name, description, private)


@tool
def delete_github_repository(repo_url: str, confirmation: str) -> str:
    """Permanently delete one GitHub repository after exact owner/repository confirmation."""
    return call_delete_github_repository(repo_url, confirmation)


@tool
def update_github_repository(
    repo_url: str,
    name: str | None = None,
    description: str | None = None,
    homepage: str | None = None,
    visibility: str | None = None,
) -> str:
    """Update repository name, description, homepage, or public/private visibility."""
    return call_update_github_repository(
        repo_url,
        name,
        description,
        homepage,
        visibility,
    )


@tool
def fork_github_repository(repo_url: str, fork_name: str = "") -> str:
    """Fork a repository into the authenticated GitHub user's account."""
    return call_fork_github_repository(repo_url, fork_name)


@tool
def clone_github_repository(repo_url: str, destination: str = "") -> str:
    """Clone a repository into a destination; omit it to use the PC Downloads folder."""
    return call_clone_github_repository(repo_url, destination)


@tool
def rename_repository_file(
    repo_url: str,
    file_path: str,
    new_name: str,
    change_summary: str = "",
) -> str:
    """Rename a GitHub repository file and open a pull request."""
    return call_rename_repository_file(repo_url, file_path, new_name, change_summary)


@tool
def move_repository_file(
    repo_url: str,
    file_path: str,
    destination_path: str,
    change_summary: str = "",
) -> str:
    """Move a GitHub repository file and open a pull request."""
    return call_move_repository_file(
        repo_url,
        file_path,
        destination_path,
        change_summary,
    )


@tool
def search_repository_code(
    repo_url: str,
    pattern: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Search GitHub repository source with regex; optionally filter extensions and branch."""
    return call_search_repository_code(repo_url, pattern, file_extensions, branch)


@tool
def search_repository_text(
    repo_url: str,
    text: str,
    file_extensions: str = "",
    branch: str = "",
) -> str:
    """Search literal text in a GitHub repository."""
    return call_search_repository_text(repo_url, text, file_extensions, branch)


@tool
def compare_repository_files(
    repo_url: str,
    first_file: str,
    second_file: str,
    branch: str = "",
) -> str:
    """Compare two GitHub repository text files and return a unified diff."""
    return call_compare_repository_files(repo_url, first_file, second_file, branch)


@tool
def browse_github_repository(repo_url: str, path: str = "") -> str:
    """List a repository directory or read a text file by repository-relative path."""
    return call_browse_github_repository(repo_url, path)


@tool
def create_or_update_github_file(
    repo_url: str,
    file_path: str,
    content: str,
    change_summary: str,
) -> str:
    """Create or update one file and open a pull request in the GitHub repository."""
    return call_create_or_update_github_file(
        repo_url,
        file_path,
        content,
        change_summary,
    )


def format_assistant_content(content: object) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
        return "".join(text_parts).strip()

    raise TypeError(f"Unsupported assistant content type: {type(content).__name__}")


def build_chatbot():

    print("Initializing chatbot...")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")

    tools = [
        connect_github_account,
        list_github_repositories,
        create_github_repository,
        update_github_repository,
        fork_github_repository,
        clone_github_repository,
        rename_repository_file,
        move_repository_file,
        search_repository_code,
        search_repository_text,
        compare_repository_files,
        delete_github_repository,
        browse_github_repository,
        create_or_update_github_file,
    ]
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
    ).bind_tools(tools)

    def respond(state: MessagesState):
        response = model.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("respond", respond)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "respond")
    graph.add_conditional_edges("respond", tools_condition)
    graph.add_edge("tools", "respond")

    return graph.compile()


def create_chat_http_server(chatbot, host: str = "127.0.0.1", port: int = 8081):
    sessions: dict[str, list] = {}
    sessions_lock = threading.Lock()

    class ChatRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, str]) -> None:
            response = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": "Not found. Use GET /health or POST /chat."})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/chat":
                self._send_json(404, {"error": "Not found. Send chat requests to POST /chat."})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Content-Length must be a valid integer."})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "Provide a JSON request body."})
                return
            if content_length > MAX_CHAT_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body exceeds the 1 MB limit."})
                return

            try:
                request = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json(400, {"error": "Request body must be valid UTF-8 JSON."})
                return
            if not isinstance(request, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return

            message = request.get("message")
            if not isinstance(message, str) or not message.strip():
                self._send_json(400, {"error": "Provide a non-empty string 'message'."})
                return

            session_id = request.get("session_id")
            if session_id is None:
                session_id = str(uuid.uuid4())
            elif not isinstance(session_id, str) or not session_id.strip():
                self._send_json(400, {"error": "'session_id' must be a non-empty string."})
                return

            with sessions_lock:
                messages = sessions.setdefault(session_id, [])
                previous_messages = messages.copy()
                messages.append(HumanMessage(content=message.strip()))
                try:
                    result = chatbot.invoke({"messages": messages})
                    updated_messages = result["messages"]
                    if not updated_messages:
                        raise RuntimeError("The assistant returned no messages.")
                    response_content = format_assistant_content(updated_messages[-1].content)
                    if not response_content:
                        raise RuntimeError("The assistant returned an empty response.")
                    sessions[session_id] = updated_messages
                except Exception as error:
                    sessions[session_id] = previous_messages
                    self._send_json(500, {"error": str(error)})
                    return

            self._send_json(
                200,
                {
                    "session_id": session_id,
                    "response": response_content,
                },
            )

        def log_message(self, format_string: str, *args: object) -> None:
            print(f"Chat HTTP: {format_string % args}")

    return ThreadingHTTPServer((host, port), ChatRequestHandler)


def run_cli(chatbot) -> None:
    messages = []

    print("\nLangGraph Gemini Chatbot")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_input:
            continue

        previous_messages = messages.copy()
        messages.append(HumanMessage(content=user_input))
        try:
            result = chatbot.invoke({"messages": messages})
            messages = result["messages"]
            response_content = format_assistant_content(messages[-1].content)
            if not response_content:
                raise RuntimeError("The assistant returned an empty response.")
            console.print()
            console.print("[bold cyan]Assistant[/bold cyan]")
            console.print(Markdown(response_content))
            console.print()
        except Exception as error:
            messages = previous_messages
            print("\nError:", error, "\n")


def main():
    parser = argparse.ArgumentParser(description="LangGraph Gemini chatbot HTTP API.")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the original interactive terminal chatbot instead of HTTP.",
    )
    args = parser.parse_args()
    chatbot = build_chatbot()

    if args.cli:
        run_cli(chatbot)
        return

    host = os.getenv("CHATBOT_HOST", "127.0.0.1")
    port = int(os.getenv("CHATBOT_PORT", "8081"))
    server = create_chat_http_server(chatbot, host, port)
    print(f"Chatbot HTTP API listening on http://{host}:{port}")
    print("POST JSON to /chat; GET /health to check readiness.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down chatbot HTTP API.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
