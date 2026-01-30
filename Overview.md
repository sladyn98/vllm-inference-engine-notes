Learning Notes


1. CLI entry (main.py):
    - Dispatches to subcommands
    - serve subcommand → run_server() → starts HTTP API
2. serve subcommand (serve.py):
    - Handles CLI args
    - Routes to single/multi/headless execution
    - Most common: single API server
3. Python API (llm.py):
    - LLM class is the high-level interface
    - __init__ sets up the engine
    - generate() runs inference

Lets look at the actual inference engine. 

LLM builds the EngineArgs, then calls LLMEngine.from_engine_args(...)
LLMEngine:
* Builds VLLMConfig and picks an Executor
* Owns InputProcessor, OuptutProcessor and an ENgineCoreClient
* adds_request -> turns user prompts into EngineCoreRequests and sends them to EngineCore
* step() -> pulls one "iteration" of outputs from ENgineCore and post processes them 
Engine Core
* Owns the model, KV Cache and the scheduler
* Implements the true inner loop of inference. 