import asyncio, json
import edge_tts

async def synth(text, voice):
    for attempt in range(6):
        try:
            c = edge_tts.Communicate(text, voice)
            bounds = []
            buf = bytearray()
            async for chunk in c.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    bounds.append(chunk)
            if buf:
                open("data/test_tts.mp3","wb").write(buf)
                return bounds
        except Exception as e:
            print("attempt", attempt, type(e).__name__, str(e)[:100])
            await asyncio.sleep(1.5 * (attempt + 1))
    return None

async def main():
    b = await synth("Привет! Это проверка синтеза речи для нейросети.", "ru-RU-DmitryNeural")
    print(json.dumps(b[:3], ensure_ascii=False, indent=2) if b else "FAILED")
    print("words:", len(b) if b else 0)

asyncio.run(main())
