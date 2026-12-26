"""The small documents we turn into vectors. Add or change them to experiment."""

DOCUMENTS = [
    "A refund takes five days to reach your bank account.",
    "You can get your money back within 30 days of buying.",
    "Shipping takes two days inside the city.",
    "Your parcel will arrive on Friday morning.",
    "Click 'Forgot password' to reset your password.",
    "Python is a popular programming language.",
    "Redis keeps data in memory, so it is very fast.",
    "Dogs love going for long walks.",
    "Tea is made by pouring hot water over tea leaves.",
    "The Moon goes around the Earth in about 27 days.",

    # Same meaning, different words - the vectors should be close together.
    "The film was boring and I almost fell asleep.",
    "That movie was so dull, I could barely stay awake.",
    "I kept yawning because nothing exciting happened on the screen.",

    # Similar words, different meaning - "bank" is something else each time.
    "I went to the bank to deposit some money.",
    "I went to the bank to sit by the river.",
    "You can bank on me to be there.",
]
