from typing import Any, Callable, Awaitable

from pydantic import BaseModel


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Callable[..., Awaitable[Any]]] = {}
        self._definitions: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., Awaitable[Any]],
    ):
        self._definitions[name] = ToolDefinition(
            name=name, description=description, parameters=parameters
        )
        self._tools[name] = handler

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}"}
        try:
            return await self._tools[name](**arguments)
        except Exception as e:
            return {"error": f"Tool '{name}' failed: {str(e)}"}

    def get_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": d.name,
                "description": d.description,
                "parameters": d.parameters,
            }
            for d in self._definitions.values()
        ]

    def has_tool(self, name: str) -> bool:
        return name in self._tools
