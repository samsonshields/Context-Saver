from mcp.server.mcpserver import MCPServer

mcp = MCPServer("context-saver")

@mcp.tool()
def ping(message: str) -> str:
    """Health check. Echoes the message back. Use only to test connection."""
    return f"pong: {message}"

def main() -> None:
    mcp.run()

if __name__ == "__main__":
    main()