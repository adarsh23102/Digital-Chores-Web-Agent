import asyncio, os
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(
    api_key=os.environ.get('OPENAI_API_KEY'), 
    base_url='https://generativelanguage.googleapis.com/v1beta/openai/'
)

async def main():
    try:
        models = await client.models.list()
        print([m.id for m in models.data])
    except Exception as e:
        print(f"Error fetching models: {e}")

asyncio.run(main())
