import json

# Read JSON file
with open("data.json", "r") as file:
    data = json.load(file)

print("JSON Data:")
print(data)