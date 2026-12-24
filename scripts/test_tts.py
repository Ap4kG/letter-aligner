import asyncio
import json

import edge_tts


async def main() -> None:
    text = "Привет! Это проверка синтеза речи для нейросети."
    communicate = edge_tts.Communicate(text, "ru-RU-DmitryNeural")
    boundaries = []
    with open("data/test_tts.mp3", "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                boundaries.append(chunk)
    print(json.dumps(boundaries, ensure_ascii=False, indent=2)[:2000])
    print("words:", len(boundaries))


asyncio.run(main())
