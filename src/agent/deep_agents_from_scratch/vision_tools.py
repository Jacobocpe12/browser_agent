import os
import base64
import datetime
import asyncio
import uuid
from io import BytesIO
from typing import Optional, Dict
from PIL import Image as PILImage
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool


# ----------------------------------------------------------------
# ARG SCHEMA
# ----------------------------------------------------------------
class DescribeElementArgs(BaseModel):
    ref: Optional[str] = Field(None, description="Unique element reference ID (e.g. 'e280').")
    element: Optional[str] = Field(None, description="Human-readable name (e.g. 'Search Button').")
    full_page: bool = Field(False, description="Whether to capture the full page.")


# ----------------------------------------------------------------
# IMAGE HELPER
# ----------------------------------------------------------------
def downscale_base64_image(img_b64: str, max_width: int = 1024, max_height: int = 1024) -> str:
    """Downscale a base64 image to reduce processing time."""
    image_data = base64.b64decode(img_b64)
    image = PILImage.open(BytesIO(image_data))
    image.thumbnail((max_width, max_height))
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ----------------------------------------------------------------
# SAFE TOOL CALL WRAPPER
# ----------------------------------------------------------------
async def safe_call_tool(session, tool_name, params, retries: int = 2):
    """Retry Playwright MCP tool calls if element references go stale."""
    for attempt in range(retries + 1):
        try:
            return await session.call_tool(tool_name, params)
        except Exception as e:
            err = str(e)
            if "Ref" in err and "not found" in err:
                print(f"⚠️ Stale element ref detected (attempt {attempt+1}/{retries}). Refreshing snapshot...")
                await session.call_tool("browser_snapshot", {})  # refresh DOM
                await asyncio.sleep(0.5)
                continue
            # Some MCP implementations wrap the error differently
            if "page snapshot" in err or "not visible" in err:
                print(f"⚠️ Element invalid or not visible — retrying after snapshot.")
                await session.call_tool("browser_snapshot", {})
                await asyncio.sleep(0.5)
                continue
            raise
    raise RuntimeError(f"❌ Failed to call {tool_name} after {retries} retries (stale ref).")


# ----------------------------------------------------------------
# MAIN TOOL FUNCTION
# ----------------------------------------------------------------
async def describe_element(
    session,
    vision_client,
    ref: Optional[str] = None,
    element: Optional[str] = None,
    full_page: bool = False,
) -> str:
    """Take a screenshot (of an element or full page) and describe it visually using GPT-4o."""
    print(f"[{datetime.datetime.now().isoformat()}] 🟢 describe_element started")

    params = {}
    if full_page:
        params["fullPage"] = True
    if element:
        params["element"] = element
    if ref:
        params["ref"] = ref

    # Capture screenshot via MCP (with safety wrapper)
    shot = await safe_call_tool(session, "browser_take_screenshot", params)
    img_b64 = None

    for c in getattr(shot, "content", []):
        c_type = getattr(c, "type", None) or (c.get("type") if isinstance(c, dict) else None)
        data = getattr(c, "data", None) or (c.get("data") if isinstance(c, dict) else None)
        if c_type in ["blob", "image"]:
            img_b64 = data
            break

    if not img_b64:
        content_types = [getattr(c, "type", type(c)) for c in getattr(shot, "content", [])]
        return f"❌ No image data found. Content types: {content_types}"

    # Optional: downscale before sending to GPT
    img_b64 = downscale_base64_image(img_b64)

    os.makedirs("screenshots", exist_ok=True)
    out_path = f"screenshots/{element or 'page'}_{ref or 'full'}.png"
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(img_b64))

    # Analyze image using GPT-4o-mini vision
    resp = vision_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in factual detail."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}} ,
                ],
            }
        ],
    )

    msg = resp.choices[0].message
    content = msg.content or "⚠️ No content returned from vision model"
    print(f"[{datetime.datetime.now().isoformat()}] ✅ describe_element completed successfully")
    return content


# ----------------------------------------------------------------
# BACKGROUND TASK MANAGER
# ----------------------------------------------------------------
pending_tasks: Dict[str, asyncio.Task] = {}

class GetAsyncResultArgs(BaseModel):
    task_id: str = Field(..., description="The unique task ID returned by start_async_visual_analysis.")


async def start_async_visual_analysis(session, vision_client, ref=None, element=None, full_page=False) -> str:
    """Launch describe_element() as a background task. Returns a task_id."""
    task_id = str(uuid.uuid4())
    print(f"[{datetime.datetime.now().isoformat()}] 🚀 Starting async visual task {task_id}")
    task = asyncio.create_task(
        describe_element(session, vision_client, ref=ref, element=element, full_page=full_page)
    )
    pending_tasks[task_id] = task
    return f"Started async visual analysis with task_id={task_id}"


async def get_async_visual_result(task_id: str) -> str:
    """Check status or fetch result of a previously started async visual task."""
    task = pending_tasks.get(task_id)
    if not task:
        return f"❌ No task found for id={task_id}"

    if not task.done():
        return f"⏳ Task {task_id} still running"

    try:
        result = await task
        del pending_tasks[task_id]
        return f"✅ Task {task_id} completed:\n{result}"
    except Exception as e:
        del pending_tasks[task_id]
        return f"⚠️ Task {task_id} failed: {e}"


# ----------------------------------------------------------------
# TOOL FACTORY (self-contained)
# ----------------------------------------------------------------
async def build_vision_tools(session, vision_client):
    """Build and return all vision-related tools bound to the given session and vision_client."""

    async def describe_element_wrapper(ref=None, element=None, full_page=False):
        return await describe_element(session, vision_client, ref, element, full_page)

    async def start_visual_async_wrapper(ref=None, element=None, full_page=False):
        return await start_async_visual_analysis(session, vision_client, ref, element, full_page)

    async def get_visual_result_wrapper(task_id: str):
        return await get_async_visual_result(task_id)

    describe_element_tool = StructuredTool(
        name="describe_element",
        description="Capture and describe an element or full page using a vision model (blocking).",
        coroutine=describe_element_wrapper,
        args_schema=DescribeElementArgs,
    )

    start_async_tool = StructuredTool(
        name="start_async_visual_analysis",
        description="Start a background visual analysis task. Returns a task_id to check later.",
        coroutine=start_visual_async_wrapper,
        args_schema=DescribeElementArgs,
    )

    get_async_result_tool = StructuredTool(
        name="get_async_visual_result",
        description="Check if a background visual task is done and fetch its result using task_id.",
        coroutine=get_visual_result_wrapper,
        args_schema=GetAsyncResultArgs,
    )

    return [start_async_tool, get_async_result_tool]
