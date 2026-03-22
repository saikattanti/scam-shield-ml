# benchmark.py
import time
import requests
import json
import asyncio

URL = "http://127.0.0.1:8000/analyze"

test_messages = [
    "Your SBI account is blocked. Click here to verify KYC immediately.",
    "Hey what time are we meeting tomorrow?",
    "Congratulations! You've won 50,000 INR. Pay 500 registration fee to claim your prize.",
    "Did you receive the documents I sent over email?",
    "URGENT: Your PhonePe wallet has a pending transaction of 15,000. Verify OTP to cancel."
]

def run_single_inference():
    print("--- Single Inference Test ---")
    latencies: list[float] = []
    
    for msg in test_messages:
        start = time.perf_counter()
        resp = requests.post(URL, json={"text": msg})
        latency = float((time.perf_counter() - start) * 1000)
        latencies.append(latency)
        
        data = resp.json()
        risk = data.get('risk_level', data.get('risk_score', 'Err'))
        device = data.get('device_used', 'CPU')
        print(f"Message: {msg[:30]}... | Risk: {risk} | {latency:.2f}ms | Using: {device}")
        
    avg = sum(latencies) / len(latencies)
    print(f"Average Single Inference: {avg:.2f}ms\n")

async def fetch_async(msg, session):
    start = time.perf_counter()
    async with session.post(URL, json={"text": msg}) as resp:
        data = await resp.json()
        latency = (time.perf_counter() - start) * 1000
        return latency, data

async def run_batch_inference(concurrency=50):
    import aiohttp
    print(f"--- Concurrent Batch Test ({concurrency} requests) ---")
    
    start_total = time.perf_counter()
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_async(test_messages[i % len(test_messages)], session) for i in range(concurrency)]
        results = await asyncio.gather(*tasks)
        
    total_time = (time.perf_counter() - start_total) * 1000
    valid_results = [r for r in results if r is not None]
    avg_latency = sum([float(r[0]) for r in valid_results]) / max(1, len(valid_results))
    
    print(f"Total time for {concurrency} requests: {total_time:.2f}ms")
    print(f"Average individual request latency: {avg_latency:.2f}ms")
    print(f"Effective throughput: {(concurrency / total_time) * 1000:.1f} req/sec\n")

if __name__ == "__main__":
    try:
        requests.get("http://127.0.0.1:8000/health")
    except requests.exceptions.ConnectionError:
        print("❌ Server not running. Start 'python server.py' first.")
        exit(1)
        
    run_single_inference()
    asyncio.run(run_batch_inference(50))
    
    # Check health for memory footprint
    health = requests.get("http://127.0.0.1:8000/health").json()
    print("--- Hardware Analytics ---")
    mem = health.get('memory_status', {})
    if mem:
        print(json.dumps(mem, indent=2))
    else:
        print("No memory stats available")
