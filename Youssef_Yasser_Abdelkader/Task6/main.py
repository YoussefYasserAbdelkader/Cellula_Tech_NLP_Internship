from agent.agent_runner import run_agent

if __name__ == "__main__":
    query = "Tell me how attention mechanisms are used."
    answer = run_agent(query)
    print("Agent answer:\n", answer)
