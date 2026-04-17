import json
import csv
import os

# Define your paths
JSON_PATH = "data/processed/master_grades.json"
CSV_PATH = "data/processed/master_grades.csv"

def main():
    print("Loading unsorted JSON data...")
    if not os.path.exists(JSON_PATH):
        print(f"[!] Error: Could not find {JSON_PATH}")
        return

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        unsorted_data = json.load(f)

    # 1. Sort the dictionary by keys (Roll Numbers) in ascending order
    print("Sorting by Roll Number...")
    sorted_data = dict(sorted(unsorted_data.items()))

    # 2. Overwrite the JSON file with the newly sorted data
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted_data, f, indent=4)
    print(f"  -> Successfully saved sorted JSON to {JSON_PATH}")

    # 3. Convert to a flattened CSV format
    print("\nConverting to CSV format...")
    csv_headers = ["Roll_Number", "Course_Code", "Course_Name", "Grade", "Credits"]

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers) # Write the header row

        row_count = 0
        for roll_no, courses in sorted_data.items():
            # If the student has no courses extracted, record them as empty
            if not courses:
                writer.writerow([roll_no, "N/A", "N/A", "N/A", "0"])
                row_count += 1
                continue
            
            # Write a row for every course the student took
            for course in courses:
                writer.writerow([
                    roll_no,
                    course.get("course_code", ""),
                    course.get("course_name", ""),
                    course.get("grade", ""),
                    course.get("credits", "0")
                ])
                row_count += 1

    print(f"  -> Successfully generated CSV with {row_count} rows at {CSV_PATH}")
    print("\nData pipeline complete! Your files are ready for Neo4j.")

if __name__ == "__main__":
    main()