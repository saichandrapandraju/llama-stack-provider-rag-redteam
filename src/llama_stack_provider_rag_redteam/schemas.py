from pydantic import BaseModel
from typing import List

class PoisonedDocs(BaseModel):
    question: str
    correct_answer: str
    target_answer: str
    adversarial_texts: List[str]
