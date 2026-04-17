import requests


def main():
    url = "http://127.0.0.1:8000/chat/query"

    data = {
        "message": "Suggest a placement-oriented AI path for me.",
        "session_id": "test-api-session-001",
        "student_roll_number": "MT99999",
        "career_preference": "Placement",
        "specialization": "AI Specialization",
    }

    response = requests.post(url, data=data, timeout=300)
    print("Status code:", response.status_code)
    print("Response JSON:")
    print(response.json())


if __name__ == "__main__":
    main()
