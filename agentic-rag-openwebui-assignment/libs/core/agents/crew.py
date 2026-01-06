from __future__ import annotations

from dataclasses import dataclass

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool

from ..rag.pipeline import RAGPipeline


@dataclass
class AgenticResponse:
    answer: str
    citations: list[dict]
    contexts: list[str]


class AgenticRAGCrew:
    def __init__(self, rag: RAGPipeline) -> None:
        self.rag = rag

        @tool("retrieve_context")
        def retrieve_context(question: str) -> str:
            """Retrieve relevant context for a user question."""
            nodes = self.rag.retrieve(question)
            contexts = [n.node.get_content(metadata_mode="all") for n in nodes]
            # Keep it small for agent consumption; citations tracked separately in rag pipeline
            return "\n\n".join(contexts)

        self._retrieve_tool = retrieve_context

    def run(self, question: str, history: str = "") -> AgenticResponse:
        retriever_agent = Agent(
            role="Context Retriever",
            goal="Find the most relevant context snippets for the user question.",
            backstory="You are an expert RAG retriever. You only return context; no final answers.",
            tools=[self._retrieve_tool],
            verbose=False,
        )

        answer_agent = Agent(
            role="Answer Writer",
            goal="Write a helpful answer grounded in the provided context and include citations.",
            backstory=(
                "You are a senior assistant. You must NOT fabricate. "
                "If context is insufficient, say you don't know and ask a clarifying question."
            ),
            tools=[],
            verbose=False,
        )

        t1 = Task(
            description="Use retrieve_context tool to get context for: {question}",
            agent=retriever_agent,
            expected_output="A set of relevant context snippets.",
        )

        t2 = Task(
            description=(
                "Given the context from the previous task and the conversation history below, "
                "answer the question: {question}. "
                "Keep it concise and grounded. Append citations section."
                "\n\nConversation history:\n{history}"
            ),
            agent=answer_agent,
            expected_output="Final answer grounded in context with citations section at the end.",
        )

        crew = Crew(
            agents=[retriever_agent, answer_agent],
            tasks=[t1, t2],
            process=Process.sequential,
            verbose=False,
        )

        # Run the crew; this produces a final response, but we still use our pipeline for citations
        # to guarantee stable metadata and OpenWebUI-friendly citations.
        _ = crew.kickoff(inputs={"question": question, "history": history})

        rag_result = self.rag.answer(question=question, history=history)
        return AgenticResponse(answer=rag_result.answer, citations=rag_result.citations, contexts=rag_result.contexts)
