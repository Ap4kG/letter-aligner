import asyncio, edge_tts, sys
print("edge_tts", edge_tts.__version__)
async def main():
    text = "Ещё одна проверка."
    c = edge_tts.Communicate(text, "ru-RU-SvetlanaNeural")
    print("ok")
    buf = bytearray()
    async for chunk in c.stream():
        print(chunk["type"], {k: v for k, v in chunk.items() if k != "data"})
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    print("bytes", len(buf))
    open("data/t6.mp3","wb").write(buf)
asyncio.run(main())
