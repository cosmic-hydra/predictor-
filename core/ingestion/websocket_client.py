import asyncio
import websockets
import json
import logging
import pandas as pd
from datetime import datetime

class L2WebSocketClient:
    def __init__(self, uri, symbols, callback):
        self.uri = uri
        self.symbols = symbols
        self.callback = callback
        self.running = True

    async def connect(self):
        async with websockets.connect(self.uri) as websocket:
            subscribe_msg = {
                "op": "subscribe",
                "args": [f"orderbook.{symbol}" for symbol in self.symbols]
            }
            await websocket.send(json.dumps(subscribe_msg))
            logging.info(f"Subscribed to {self.symbols}")

            while self.running:
                message = await websocket.recv()
                data = json.loads(message)
                await self.process_message(data)

    async def process_message(self, data):
        # Placeholder for L2 data processing
        # In a real scenario, this would transform the raw JSON into a structured format
        timestamp = datetime.now()
        if 'data' in data:
            df = pd.DataFrame(data['data'])
            df['timestamp'] = timestamp
            await self.callback(df)

    def stop(self):
        self.running = False
