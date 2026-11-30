import asyncio
import os

import discord
from dotenv import load_dotenv

from src.assistant import ask

load_dotenv()
Bot_token = os.getenv("BOT_TOKEN")

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print(f"Logged in as {client.user}. Listening for messages...")


@client.event
async def on_message(message):
    if message.author == client.user:
        return

    print(f"[{message.author}] (channel={message.channel}): {message.content}")
    answer = await asyncio.to_thread(ask, message.content, str(message.author.id))
    await message.channel.send(answer)
    print("Message Answered")


if __name__ == "__main__":
    if not Bot_token:
        raise SystemExit("BOT_TOKEN missing in .env")
    client.run(Bot_token)
