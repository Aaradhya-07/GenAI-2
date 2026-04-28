# AI Study Planner 🎓

An advanced Multi-Agent AI System built using **LangChain** and **LangGraph** to generate highly personalized and actionable study plans. The system takes a user's study topic, available time, and skill level as inputs, then orchestrates four specialized AI agents to analyze the constraints, break down the topic, schedule the lessons, and produce a motivating final plan.

Powered by **Gemini 2.5 Flash** (`ChatGoogleGenerativeAI`), this project demonstrates the powerful orchestration capabilities of stateful graph-based LLM architectures.

---

## 🌟 Features

- **Multi-Agent Orchestration**: Utilizes a DAG (Directed Acyclic Graph) architecture to pass structured data seamlessly between distinct LLM agents.
- **Dynamic Content Generation**: Adapts deeply to different topics, available hours, days, and user skill levels.
- **State Management**: Uses `langgraph`'s `TypedDict` and `StateGraph` for highly robust state sharing and execution context tracking across nodes.
- **Environment Driven Configuration**: Securely manages the Google Gemini API Key via `.env` configuration.
- **Interactive CLI Interface**: Clean and intuitive command-line interface for taking user inputs natively.

## 🏗 System Architecture

The AI Study Planner breaks down the complex generation task into four specialized agents, mapped structurally as nodes inside a LangGraph `StateGraph`:

1. **InputParserAgent**: 
   - **Role**: Structures and validates raw user input into structured and clean constraints.
   - **Action**: Generates a summarized context encapsulating the user's objective, total time capacity, and skill level.

2. **CurriculumAgent**: 
   - **Role**: Breaks the broader core topic into bite-sized, sequential subtopics/modules.
   - **Action**: Constructs a numbered list curriculum deeply aligned with the user skill constraints.
   
3. **SchedulerAgent**: 
   - **Role**: Maps the generated curriculum onto the user's explicit available schedule.
   - **Action**: Outputs a day-by-day learning mapping with localized time estimations for each module.
   
4. **SummaryAgent**: 
   - **Role**: Generates the final presentable output.
   - **Action**: Rewrites the raw schedules and curates actionable key milestones and practical mastering tips to produce a motivating study plan output. 

---

## 🛠 Prerequisites

- Python 3.8+ or higher
- A [Google Gemini API Key](https://aistudio.google.com/app/apikey)

## 💻 Installation

Follow these steps to set up the project on your local machine:

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```bash
   cd GenAI2
   ```

2. **Create a Python Virtual Environment** (highly recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   # On Windows leverage: .venv\Scripts\activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   > Dependencies include `langchain`, `langchain-google-genai`, `langgraph`, and `python-dotenv`.

4. **Set up the Environment Variables**:
   Create a `.env` file in the root directory:
   ```bash
   touch .env
   ```
   Inside `.env`, store your Gemini API Key:
   ```env
   GEMINI_API_KEY="your_actual_gemini_api_key_here"
   ```

---

## 🚀 Usage

Execute the core script to spin up the Multi-Agent interface:

```bash
python multi_agent_system.py
```

### 📝 Example Walkthrough 

When you run the script, the command-line interface will prompt you:

```text
====================================
Welcome to the AI Study Planner 🎓
====================================

What topic do you want to study? Generative AI Architectures
How many days do you have available? 10
How many hours per day can you commit? 2
What is your current skill level (beginner/intermediate/advanced)? beginner

⏳ Building your personalized study plan with LangGraph. Please wait...
```

The app orchestrates the agents, passes the context between them sequentially, and eventually yields a beautifully structured, milestone-driven final summary.

## 📂 Code Structure

```text
GenAI2/
├── multi_agent_system.py   # Main application logic incorporating the graph state and 4 agents
├── requirements.txt        # Contains required pip dependencies
├── .env                    # Environment configuration storing secrets (not tracked by git)
└── .gitignore              # Files/Directories meant to be ignored by Git
```

## 🧠 Technologies Built With

- [LangChain](https://python.langchain.com/) - Core abstraction for LLM chaining & message prompting.
- [LangGraph](https://python.langchain.com/docs/langgraph) - Framework for orchestration of multi-actor and stateful LLM operations.
- [Google Gemini API](https://ai.google.dev/) - Utilizing the lightning-fast `gemini-2.5-flash` language model.
- [Python dotenv](https://pypi.org/project/python-dotenv/) - For injecting configuration environment variables.
