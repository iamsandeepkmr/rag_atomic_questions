from app.pipeline import upload_document, ask

def main():
    doc_text = """SpaceX manufactures rockets and provides internet via Starlink. Falcon 9 is reusable. Starlink provides global satellite internet."""
    # upload_document("spacex", doc_text)

    user_prompt = "What are SpaceX's internet services and reusable rocket details?"
    answer = ask(user_prompt)

    print("Answer:\n", answer)

if __name__ == "__main__":
    main()
