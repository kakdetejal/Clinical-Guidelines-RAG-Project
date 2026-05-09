from rag_chain import generate_answer


def main():

    print("\n🏥 Healthcare RAG Chatbot")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:

        query = input("Ask your healthcare question: ")

        if query.lower() in ['exit', 'quit']:
            print("Exiting chatbot...")
            break

        try:
            answer = generate_answer(query)

            print("\nAnswer:")
            print(answer)
            print()

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()