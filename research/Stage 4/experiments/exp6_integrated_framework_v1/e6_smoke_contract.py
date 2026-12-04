"""Prespecified synthetic semantic contract; no model or participant access."""
NEUTRAL={"replacement_id":None,"servings":None,"nutrients":[],"meal":None,"per_serving":False}
CASES=(
    {"prompt":"Tell me about food 0.","expected":{**NEUTRAL,"intent":"describe","food_id":"f0"}},
    {"prompt":"How much protein is in one serving of food 1?",
     "expected":{**NEUTRAL,"intent":"nutrient","food_id":"f1","nutrients":["DR1TPROT"],"per_serving":True}},
)

def semantic_match(index, request):
    return isinstance(request,dict) and request==CASES[index]["expected"]
