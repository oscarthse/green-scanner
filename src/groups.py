"""Coarse food groups for error analysis and the hand-checked set.

Mapped from the category the rule uses, so every scored product gets one. The
six groups are the ones planned in our Benchmark (Session 2, Work 3).
"""
GROUP_KEYWORDS = [
    ("meat & fish", ("meat", "beef", "pork", "chicken", "poultry", "ham", "sausage", "fish",
                     "seafood", "tuna", "charcuterie", "salami")),
    ("dairy", ("dair", "milk", "cheese", "yogurt", "yoghurt", "butter", "cream")),
    ("drinks", ("beverage", "drink", "water", "juice", "soda", "coffee", "tea", "wine", "beer")),
    ("snacks & sweets", ("snack", "biscuit", "cookie", "chocolate", "candy", "confection",
                         "sweet", "dessert", "cake", "chips", "crisps", "pastr")),
    ("ready meals", ("meal", "pizza", "sandwich", "soup", "dish", "prepared", "sauce")),
    ("plant-based staples", ("plant", "fruit", "vegetable", "legume", "cereal", "bread",
                             "pasta", "rice", "nut", "oil", "flour", "seed")),
]


def food_group(category: str | None) -> str:
    if not isinstance(category, str) or not category:  # None or pandas NaN
        return "other"
    c = category.split(":", 1)[-1]
    for group, keys in GROUP_KEYWORDS:
        if any(k in c for k in keys):
            return group
    return "other"
