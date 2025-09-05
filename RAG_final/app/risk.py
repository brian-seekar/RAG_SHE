RISK_KEYWORDS = [
    "end it all", "worthless", "kill myself", "not worth it", "can't go on",
    "suicide", "hopeless", "give up", "hurting myself"
]

def check_for_risks(user_input: str):
    lower_input = user_input.lower()
    for keyword in RISK_KEYWORDS:
        if keyword in lower_input:
            return True, (
                "I'm really sorry you're feeling this way. You're not alone. "
                "Would it help to try a grounding exercise or hear a poem? "
                "If you're in immediate danger, please reach out to someone you trust or a local support line."
            )
    return False, ""

# This function will probably override retrieval... yet resources needed may be in the knowledge base
# Urgent/immediate response and helpful retrieval? How to have both?