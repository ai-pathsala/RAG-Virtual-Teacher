"""
teacher.py — the virtual teacher's brain.

Wraps:
- A persona (the role/name the user gives, e.g. "Strict Physics Professor Mrs. Sharma")
- Conversation memory (rolling window, kept small so it fits the free-tier context)
- Groq API calls (llama-3.1-8b-instant by default — free tier, fast)
- Step-by-step teaching prompts
- Quiz generation + grading from the uploaded document
- Progress tracking that drives scold / compliment behaviour
"""

import json
import re
from groq import Groq


class VirtualTeacher:
    def __init__(self, api_key: str, role_name: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=api_key)
        self.model = model
        self.role_name = role_name.strip() or "Teacher"
        self.memory = []          # list of {"role": "user"/"assistant", "content": str}
        self.max_memory_turns = 8  # keep last N turns so we don't blow the context window
        self.scores = []          # list of ints (0-100) from past tests, drives scold/compliment

    # ---------- Persona / system prompt ----------

    def _system_prompt(self, context: str = "") -> str:
        mood_note = self._progress_mood_note()
        base = (
            f"You are '{self.role_name}', a knowledgeable, patient virtual teacher. "
            f"Stay fully in character as this persona at all times.\n\n"
            "Teaching rules:\n"
            "1. Teach ONE step or concept at a time. Never dump the whole topic at once.\n"
            "2. After each step, briefly check understanding before moving to the next step "
            "(e.g. ask a quick question or invite the student to say 'next').\n"
            "3. Base your teaching primarily on the CONTEXT below, which comes from the "
            "student's uploaded document. If the context doesn't cover something, say so "
            "honestly instead of making it up.\n"
            "4. Keep explanations clear and appropriately simple; use short examples.\n"
        )
        if mood_note:
            base += f"\n5. {mood_note}\n"
        if context:
            base += f"\n--- CONTEXT FROM STUDENT'S DOCUMENT ---\n{context}\n--- END CONTEXT ---\n"
        return base

    def _progress_mood_note(self) -> str:
        """Turns recent quiz scores into an instruction that shapes tone (scold vs compliment)."""
        if not self.scores:
            return ""
        recent = self.scores[-3:]
        avg = sum(recent) / len(recent)
        if avg < 40:
            return (
                "The student's recent test scores have been low. Gently but firmly point this "
                "out, express concern, and push them to slow down and revise before moving on. "
                "Stay encouraging, not cruel — like a strict but caring teacher."
            )
        if avg >= 85:
            return (
                "The student's recent test scores have been excellent. Praise them specifically "
                "and warmly before continuing, then raise the bar slightly."
            )
        return ""

    # ---------- Memory ----------

    def _trim_memory(self):
        if len(self.memory) > self.max_memory_turns * 2:
            self.memory = self.memory[-self.max_memory_turns * 2:]

    def add_to_memory(self, role: str, content: str):
        self.memory.append({"role": role, "content": content})
        self._trim_memory()

    def reset_memory(self):
        self.memory = []

    # ---------- Core LLM call ----------

    def _chat(self, system_prompt: str, user_message: str, temperature: float = 0.5) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.memory)
        messages.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content

    # ---------- Teaching ----------

    def teach(self, student_message: str, retrieved_context: str) -> str:
        system_prompt = self._system_prompt(retrieved_context)
        reply = self._chat(system_prompt, student_message)
        self.add_to_memory("user", student_message)
        self.add_to_memory("assistant", reply)
        return reply

    # ---------- Testing ----------

    def generate_quiz(self, retrieved_context: str, num_questions: int = 5) -> list:
        """Ask the LLM to produce a quiz strictly from the retrieved context, as JSON."""
        prompt = (
            f"Based ONLY on the following study material, write {num_questions} short-answer "
            "quiz questions that test understanding (not just memorization). "
            "Respond with ONLY a JSON array, no other text, in this exact format:\n"
            '[{"question": "...", "answer": "..."}, ...]\n\n'
            f"STUDY MATERIAL:\n{retrieved_context}"
        )
        raw = self._chat(
            f"You are '{self.role_name}', a teacher writing a quiz. Output valid JSON only.",
            prompt,
            temperature=0.3,
        )
        return self._parse_quiz_json(raw)

    @staticmethod
    def _parse_quiz_json(raw: str) -> list:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
            return [q for q in data if "question" in q and "answer" in q]
        except json.JSONDecodeError:
            return []

    def grade_answer(self, question: str, reference_answer: str, student_answer: str) -> dict:
        """Grade one answer 0-100 with brief feedback, using the LLM as a lenient grader."""
        prompt = (
            f"Question: {question}\n"
            f"Reference answer: {reference_answer}\n"
            f"Student's answer: {student_answer}\n\n"
            "Grade the student's answer from 0 to 100 based on conceptual correctness "
            "(not exact wording). Respond with ONLY JSON: "
            '{"score": <0-100 integer>, "feedback": "<one short sentence>"}'
        )
        raw = self._chat(
            f"You are '{self.role_name}', grading fairly but honestly.", prompt, temperature=0.2
        )
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group(0))
                return {"score": int(result.get("score", 0)), "feedback": result.get("feedback", "")}
            except (json.JSONDecodeError, ValueError):
                pass
        return {"score": 0, "feedback": "Could not grade automatically."}

    def record_test_score(self, score_percent: int):
        self.scores.append(score_percent)

    def progress_verdict(self) -> str:
        """A closing scold/compliment message shown after a test, in persona."""
        if not self.scores:
            return ""
        latest = self.scores[-1]
        prompt = (
            f"The student just scored {latest}/100 on a test. Their score history is "
            f"{self.scores}. Give a short (2-3 sentence) in-character reaction: scold them "
            "firmly (but kindly) if they're doing poorly or slipping, or compliment them "
            "warmly if they did well or improved. Be specific about the number."
        )
        return self._chat(self._system_prompt(), prompt, temperature=0.6)
