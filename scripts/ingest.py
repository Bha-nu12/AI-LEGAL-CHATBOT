import os
import argparse
from ai.chatbot import Chatbot

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents for AI Legal Chatbot")
    parser.add_argument("--source", default="data/", help="Source directory to ingest")
    args = parser.parse_args()

    bot = Chatbot()
    count = bot.ingest_documents(args.source)
    print(f"Ingested {count} file(s) from {args.source}")
