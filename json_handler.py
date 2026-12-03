
import json

# Sample data
employee = {
    "name": "Hanif",
    "role": "DevOps Engineer",
    "skills": ["Python", "Docker", "AWS"],
    "experience": "Beginner"
}

# Write JSON file
try:
    with open("employee.json", "w") as file:
        json.dump(employee, file, indent=4)

    print("JSON file created successfully!")

except (OSError, TypeError, ValueError) as error:
    print("JSON writing error:", error)


# Read JSON file
try:
    with open("employee.json", "r") as file:
        data = json.load(file)

    print("Employee details:")
    print(json.dumps(data, indent=4))

except FileNotFoundError:
    print("Error: JSON file not found!")

except json.JSONDecodeError:
    print("Error: Invalid JSON format!")

except OSError as error:
    print("JSON reading error:", error)
