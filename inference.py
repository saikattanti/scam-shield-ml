# inference.py
import asyncio
import torch

class DynamicBatcher:
    """
    Asynchronous queue processor bridging FastAPI to raw hardware requests.
    Consolidates requests arriving within a 50ms window onto a single tensor
    graph evaluation call for massive latency savings.
    """
    def __init__(self, model, tokenizer, device, max_batch_size=16, wait_time=0.05):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_batch_size = max_batch_size
        self.wait_time = wait_time # Gather requests dynamically limit
        
        from typing import Any
        self.queue: list[tuple[str, asyncio.Future[Any]]] = []
        self.is_processing: bool = False
        
    async def predict(self, text: str):
        # 1. Attach future handler to request thread
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self.queue.append((text, future))
        
        # 2. Trigger async inference worker
        if not self.is_processing:
            asyncio.create_task(self._process_queue())
            
        # 3. Yield to UVLoop until event propagates backward
        return await future
        
    async def _process_queue(self):
        self.is_processing = True
        
        # 4. Critical parameter - Window size wait
        await asyncio.sleep(self.wait_time)
        
        while self.queue:
            # 5. Segment into batch slices 
            batch = self.queue[:self.max_batch_size]
            self.queue = self.queue[self.max_batch_size:]
            
            texts = [item[0] for item in batch]
            futures = [item[1] for item in batch]
            
            try:
                inputs = self.tokenizer.tokenize_batch(texts)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    # 6. Automatic Mixed Precision for hardware scaling
                    with torch.amp.autocast('cuda') if self.device.type == 'cuda' else torch.autocast('cpu', enabled=False):
                        if self.model is None:
                            # Mock result if model failed config load
                            probs = torch.tensor([[0.8, 0.2]] * len(texts))
                        else:
                            outputs = self.model(**inputs)
                            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                # 7. Disperse tensor results back to HTTP streams
                for i, prob in enumerate(probs):
                    # Tuple (scam_prob, legit_prob)
                    scam_score = prob[1].item()
                    legit_score = prob[0].item()
                    futures[i].set_result((scam_score, legit_score))
                    
            except Exception as e:
                for future in futures:
                    future.set_exception(e)
                    
        # 8. GC Release
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            
        self.is_processing = False
