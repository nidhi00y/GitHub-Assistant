import atexit
import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

load_dotenv()

from app import build_chatbot, format_assistant_content
from mcp_client import MCP_SERVER_URL


@st.cache_resource(show_spinner=False)
def get_chatbot():
    return build_chatbot()


def save_credentials() -> None:
    gemini_api_key = st.session_state.get("gemini_api_key_input", "").strip()
    github_token = st.session_state.get("github_token_input", "").strip()
    if not gemini_api_key and not github_token:
        st.session_state["credential_message"] = "Enter at least one credential to save."
        return

    if gemini_api_key:
        os.environ["GEMINI_API_KEY"] = gemini_api_key
        st.session_state["gemini_api_key_input"] = ""
    if github_token:
        os.environ["GITHUB_TOKEN"] = github_token
        st.session_state["github_token_input"] = ""

    get_chatbot.clear()
    get_mcp_server_manager.clear()
    st.session_state["credential_message"] = (
        "Credentials saved in memory for this app process. They were not written to disk."
    )


class MCPServerManager:
    def __init__(self, url: str):
        self.url = url
        self.process: subprocess.Popen | None = None
        self.tool_names: list[str] = []

    @staticmethod
    async def _list_server_tools(url: str) -> list[str]:
        async with streamable_http_client(url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.list_tools()
        return [tool.name for tool in result.tools]

    def _list_server_tools_sync(self) -> list[str]:
        return asyncio.run(self._list_server_tools(self.url))

    def _local_endpoint(self) -> tuple[str, int] | None:
        parsed = urlparse(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            return None
        if parsed.path.rstrip("/") != "/mcp":
            return None
        return parsed.hostname, parsed.port or 80

    def _port_is_open(self, host: str, port: int) -> bool:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            return False

    def _stop_owned_process(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)

    def close(self) -> None:
        self._stop_owned_process()

    def connect(self) -> list[str]:
        endpoint = self._local_endpoint()
        if endpoint is None:
            self.tool_names = self._list_server_tools_sync()
            return self.tool_names

        host, port = endpoint
        if self._port_is_open(host, port):
            try:
                self.tool_names = self._list_server_tools_sync()
            except Exception as error:
                raise RuntimeError(
                    f"{host}:{port} is already in use, but does not respond as an MCP "
                    f"Streamable HTTP server at {self.url}: {error}"
                ) from error
            return self.tool_names

        server_path = Path(__file__).with_name("mcp_server.py")
        environment = os.environ.copy()
        environment["MCP_HOST"] = host
        environment["MCP_PORT"] = str(port)
        self.process = subprocess.Popen(
            [sys.executable, str(server_path)],
            cwd=str(server_path.parent),
            env=environment,
            stdout=subprocess.DEVNULL,
        )
        atexit.register(self._stop_owned_process)

        last_error: Exception | None = None
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    "The MCP server exited during startup. Check its configuration "
                    "and the Streamlit terminal output."
                )
            try:
                self.tool_names = self._list_server_tools_sync()
                return self.tool_names
            except Exception as error:
                last_error = error
                time.sleep(0.25)

        self._stop_owned_process()
        raise RuntimeError(
            f"The MCP server did not become ready at {self.url} within 20 seconds: "
            f"{last_error}"
        )


@st.cache_resource(
    show_spinner=False,
    on_release=lambda manager: manager.close(),
)
def get_mcp_server_manager(url: str) -> MCPServerManager:
    manager = MCPServerManager(url)
    manager.connect()
    return manager


def _get_tool_calls(messages: list) -> list[str]:
    names = []
    for message in messages:
        for tool_call in getattr(message, "tool_calls", []):
            name = tool_call.get("name")
            if name and name not in names:
                names.append(name)
    return names


def _render_message(message: dict[str, object]) -> None:
    with st.chat_message(str(message["role"])):
        if message.get("tools"):
            with st.expander("MCP tools used"):
                for name in message["tools"]:
                    st.code(name, language="text")
        st.markdown(str(message["content"]))


st.set_page_config(
    page_title="GitHub assistant",
    page_icon=":material/hub:",
    layout="centered",
)

st.title("GitHub assistant", icon=":material/hub:")
st.caption("Manage GitHub repositories and files through your connected MCP tools.")

with st.sidebar:
    st.header("Connection")
    st.caption(f"MCP endpoint: {MCP_SERVER_URL}")

    with st.expander("Configure credentials", expanded=not os.getenv("GEMINI_API_KEY")):
        st.caption("Credentials stay in memory and are not saved to a file.")
        with st.form("credentials_form"):
            st.text_input(
                "Gemini API key",
                type="password",
                placeholder="Leave blank to keep the current key",
                key="gemini_api_key_input",
            )
            st.text_input(
                "GitHub token",
                type="password",
                placeholder="Leave blank to keep the current token",
                key="github_token_input",
            )
            st.form_submit_button(
                "Save credentials",
                type="primary",
                width="stretch",
                on_click=save_credentials,
            )
        if message := st.session_state.pop("credential_message", None):
            st.success(message)

    if os.getenv("GEMINI_API_KEY"):
        st.badge("Gemini key configured", icon=":material/check_circle:", color="green")
    else:
        st.error("GEMINI_API_KEY is missing. Add it to .env before starting the app.")

    if os.getenv("GITHUB_TOKEN"):
        st.badge("GitHub token configured", icon=":material/check_circle:", color="green")
    else:
        st.warning("GITHUB_TOKEN is not set. Private repositories and write actions need it.")

    st.button(
        "New conversation",
        icon=":material/add_comment:",
        width="stretch",
        on_click=lambda: st.session_state.update(
            {"chat_messages": [], "graph_messages": []}
        ),
    )

    st.header("What you can ask")
    st.markdown(
        "- Connect to an account and list repositories\n"
        "- Create, update, fork, clone, or delete repositories\n"
        "- Browse, search, compare, rename, or move repository files\n"
        "- Create or update a file through a pull request"
    )
    st.caption(
        "For destructive actions, confirm the exact repository when asked. "
        "Repository file changes are proposed as pull requests."
    )

if not os.getenv("GEMINI_API_KEY"):
    st.stop()

st.session_state.setdefault("chat_messages", [])
st.session_state.setdefault("graph_messages", [])

try:
    with st.spinner("Connecting to the MCP server..."):
        manager = get_mcp_server_manager(MCP_SERVER_URL)
    st.success(f"Connected to MCP ({len(manager.tool_names)} tools available).")
    with st.expander("Available MCP tools"):
        st.code("\n".join(manager.tool_names), language="text")
except Exception as error:
    st.error(f"Could not connect to MCP: {error}")
    st.stop()

try:
    chatbot = get_chatbot()
except Exception as error:
    st.error(f"Could not initialize the chatbot: {error}")
    st.stop()

for stored_message in st.session_state.chat_messages:
    _render_message(stored_message)

if not st.session_state.chat_messages:
    st.info(
        "Try: “List repositories at `https://github.com/username`” or "
        "“Search `https://github.com/owner/repo` for `console.log`”."
    )

prompt = st.chat_input(
    "Ask about a GitHub account or repository",
    submit_mode="disable",
)

if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    _render_message({"role": "user", "content": prompt})

    previous_graph_messages = st.session_state.graph_messages.copy()
    st.session_state.graph_messages.append(HumanMessage(content=prompt))
    try:
        with st.chat_message("assistant"):
            with st.spinner("Working with Gemini and GitHub..."):
                result = chatbot.invoke(
                    {"messages": st.session_state.graph_messages}
                )

            updated_graph_messages = result["messages"]
            if not updated_graph_messages:
                raise RuntimeError("The assistant returned no messages.")
            response = format_assistant_content(updated_graph_messages[-1].content)
            if not response:
                raise RuntimeError("The assistant returned an empty response.")

            tools_used = _get_tool_calls(
                updated_graph_messages[len(previous_graph_messages):]
            )
            if tools_used:
                with st.expander("MCP tools used"):
                    for tool_name in tools_used:
                        st.code(tool_name, language="text")
            st.markdown(response)

        st.session_state.graph_messages = updated_graph_messages
        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": response,
                "tools": tools_used,
            }
        )
    except Exception as error:
        st.session_state.graph_messages = previous_graph_messages
        error_message = f"Request failed: {error}"
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": error_message}
        )
        st.error(error_message)
