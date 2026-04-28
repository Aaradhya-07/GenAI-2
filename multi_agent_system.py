"""
AI Study Planner - Multi-Agent System using LangChain and LangGraph

This system takes a study topic, available time, and skill level to produce a 
structured, actionable study plan. It uses 4 sequential LangChain agents:
1. InputParserAgent: Structures and validates raw user input.
2. CurriculumAgent: Breaks the topic into ordered modules.
3. SchedulerAgent: Maps the modules onto the available schedule.
4. SummaryAgent: Generates a motivating final plan output.

Requires: GEMINI_API_KEY environment variable.
"""

import os
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END


# State definition for the graph
class StudyPlanState(TypedDict, total=False):
    raw_input: Dict[str, Any]
    parsed_input: str
    curriculum: str
    schedule: str
    final_summary: str


def input_parser_agent(state: StudyPlanState) -> Dict[str, Any]:
    """Parses and validates raw user input. Structures it into clean state fields."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    raw = state.get("raw_input", {})
    
    prompt = (
        f"Parse the following study request into a concise summary of constraints:\n"
        f"Topic: {raw.get('topic', '')}\n"
        f"Available Days: {raw.get('days', '')}\n"
        f"Hours per day: {raw.get('hours', '')}\n"
        f"Skill Level: {raw.get('skill', '')}\n\n"
        f"Output a clean paragraph summarizing the user's objective, total time, and skill level."
    )
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"parsed_input": response.content}


def curriculum_agent(state: StudyPlanState) -> Dict[str, Any]:
    """Breaks the topic into ordered subtopics/modules considering skill level."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    
    prompt = (
        f"Based on the following user info, create a curriculum broken into sequential modules.\n"
        f"User Constraints:\n{state.get('parsed_input', '')}\n\n"
        f"Provide a numbered list of subtopics/modules with a short description for each."
    )
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"curriculum": response.content}


def scheduler_agent(state: StudyPlanState) -> Dict[str, Any]:
    """Maps the curriculum modules onto the available days and hours."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    
    prompt = (
        f"Create a day-by-day schedule mapping the following curriculum to the available time.\n"
        f"User Constraints:\n{state.get('parsed_input', '')}\n\n"
        f"Curriculum:\n{state.get('curriculum', '')}\n\n"
        f"Output exactly a day-by-day schedule with time estimates for each module."
    )
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"schedule": response.content}


def summary_agent(state: StudyPlanState) -> Dict[str, Any]:
    """Takes the full plan and writes a clean, motivating final output."""
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    
    prompt = (
        f"Write a motivating final study plan output that includes:\n"
        f"1. A brief summary of the plan overview.\n"
        f"2. Key milestones based on the curriculum and schedule.\n"
        f"3. 3 practical tips for mastering the topic.\n\n"
        f"User Constraints:\n{state.get('parsed_input', '')}\n"
        f"Curriculum:\n{state.get('curriculum', '')}\n"
        f"Schedule:\n{state.get('schedule', '')}\n\n"
        f"Make it clean, structured, and easy to read. Output only the final formatted text."
    )
    
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_summary": response.content}


def build_graph() -> StateGraph:
    """Compiles the LangGraph flow."""
    workflow = StateGraph(StudyPlanState)
    
    # Add agent nodes
    workflow.add_node("InputParser", input_parser_agent)
    workflow.add_node("Curriculum", curriculum_agent)
    workflow.add_node("Scheduler", scheduler_agent)
    workflow.add_node("Summary", summary_agent)
    
    # Define edges
    workflow.set_entry_point("InputParser")
    workflow.add_edge("InputParser", "Curriculum")
    workflow.add_edge("Curriculum", "Scheduler")
    workflow.add_edge("Scheduler", "Summary")
    workflow.add_edge("Summary", END)
    
    return workflow.compile()


def main():
    print("====================================")
    print("Welcome to the AI Study Planner 🎓")
    print("====================================\n")
    
    if not os.environ.get("GEMINI_API_KEY"):
        print("Error: GEMINI_API_KEY environment variable is not set.")
        print("Please set it before running:")
        print("export GEMINI_API_KEY='your_api_key_here'")
        return

    try:
        topic = input("What topic do you want to study? ").strip()
        if not topic:
            print("Error: Topic cannot be empty.")
            return
            
        days = input("How many days do you have available? ").strip()
        hours = input("How many hours per day can you commit? ").strip()
        skill = input("What is your current skill level (beginner/intermediate/advanced)? ").strip()
        
        print("\n⏳ Building your personalized study plan with LangGraph. Please wait...\n")
        
        # Build and run the graph
        app = build_graph()
        
        initial_state: StudyPlanState = {"raw_input": {
            "topic": topic,
            "days": days,
            "hours": hours,
            "skill": skill
        }}
        
        final_state = app.invoke(initial_state)
        
        print("-" * 50)
        print(" YOUR AI STUDY PLAN ".center(50, "="))
        print("-" * 50 + "\n")
        
        print(final_state.get("final_summary", "Failed to generate summary."))
        
        print("\n" + "=" * 50)
        print("Happy studying!")
        
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user. Exiting...")
    except Exception as e:
        print(f"\n\nAn unexpected error occurred: {e}")


if __name__ == "__main__":
    main()
