
import csv

# Write CSV file
students = [
    {"name": "Hanif", "age": 24, "city": "Thane"},
    {"name": "Rahul", "age": 25, "city": "Mumbai"},
    {"name": "Aman", "age": 23, "city": "Pune"}
]

try:
    with open("output.csv", "w", newline="") as file:
        fieldnames = ["name", "age", "city"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(students)

    print("CSV file created successfully!")

except (OSError, csv.Error) as error:
    print("CSV writing error:", error)


# Read CSV file
try:
    with open("output.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            print(row)

except FileNotFoundError:
    print("Error: CSV file not found!")

except (OSError, csv.Error) as error:
    print("CSV reading error:", error)
