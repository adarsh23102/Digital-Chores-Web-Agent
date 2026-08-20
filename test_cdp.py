import asyncio
import json
from playwright.async_api import async_playwright

async def run():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context()
        page = await ctx.new_page()
        await page.goto('https://example.com')
        client = await ctx.new_cdp_session(page)
        tree = await client.send('Accessibility.getFullAXTree')
        print(json.dumps(tree['nodes'][:2], indent=2))
        await b.close()

asyncio.run(run())
