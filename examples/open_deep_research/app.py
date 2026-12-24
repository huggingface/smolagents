from run import create_agent

from smolagents.gradio_ui import GradioUI


# Pass the function, so that each session has its own agent and browser
demo = GradioUI(create_agent)

if __name__ == "__main__":
    demo.launch()
