import os
import json
import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
 
def main():
    try:
        # Load configuration settings
        load_dotenv()
       
        # Azure OpenAI configuration - Using your gpt-4o-mini deployment
        azure_oai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_oai_key = os.getenv("AZURE_OPENAI_KEY")
        azure_oai_deployment = "gpt-4o-mini"  # Your deployment name
       
        # Azure AI Search configuration
        azure_search_endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
        azure_search_key = os.getenv("AZURE_SEARCH_KEY")
        azure_search_index = os.getenv("AZURE_SEARCH_INDEX")
       
        print("🔧 Configuration Check:")
        print(f"OpenAI Endpoint: {azure_oai_endpoint}")
        print(f"OpenAI Deployment: {azure_oai_deployment}")
        print(f"Search Endpoint: {azure_search_endpoint}")
        print(f"Search Index: {azure_search_index}")
       
        # Initialize clients
        openai_client = AzureOpenAI(
            azure_endpoint=azure_oai_endpoint,
            api_key=azure_oai_key,
            api_version="2025-01-01-preview",  # Your API version
            http_client=httpx.Client(transport=httpx.HTTPTransport(trust_env=False))
        )
       
        search_client = SearchClient(
            endpoint=azure_search_endpoint,
            index_name=azure_search_index,
            credential=AzureKeyCredential(azure_search_key)
        )
       
        print("🚀 Insurance Document RAG System Ready!")
        print("✅ Connected to Azure OpenAI (gpt-4o-mini) and AI Search")
        print("\nAsk specific questions about insurance policies:\n")
       
        while True:
            # Get user question
            question = input("\n🧑‍💼 Customer Question (or 'quit' to exit): ").strip()
           
            if question.lower() == 'quit':
                break
               
            if not question:
                continue
               
            print(f"\n🔍 Searching for: '{question}'")
           
            try:
                # STEP 1: Search for relevant documents
                search_results = search_client.search(
                    search_text=question,
                    select=["content", "metadata_storage_name", "keyphrases"],
                    top=3,
                    include_total_count=True
                )
               
                # Get results
                results_list = list(search_results)
                total_count = search_results.get_count()
               
                print(f"📄 Found {total_count} relevant document sections")
               
                if total_count == 0:
                    print("❌ No relevant documents found. Try different keywords.")
                    continue
               
                # STEP 2: Build context from search results
                context_parts = []
                for i, result in enumerate(results_list, 1):
                    content = result.get('content', '')
                    doc_name = result.get('metadata_storage_name', 'Unknown')
                   
                    if content:
                        # Extract relevant portion (first 1500 chars to avoid token limits)
                        relevant_content = content[:1500] + "..." if len(content) > 1500 else content
                        context_parts.append(f"--- Document Section {i} ---\n{relevant_content}")
                        print(f"   ✅ Using document: {doc_name}")
               
                # Combine context
                context = "\n\n".join(context_parts)
               
                # STEP 3: Generate answer using Azure OpenAI
                print("🤖 Generating intelligent response with gpt-4o-mini...")
               
                response = openai_client.chat.completions.create(
                    model=azure_oai_deployment,
                    messages=[
                        {
                            "role": "system",
                            "content": """You are a helpful insurance policy expert. Use ONLY the provided insurance documents to answer customer questions accurately.
                            If the information is not in the documents, say "Based on the available documents, this information is not specified."
                            Provide specific details, section references when possible, and be concise and helpful."""
                        },
                        {
                            "role": "user",
                            "content": f"""CUSTOMER QUESTION: {question}
 
RELEVANT INSURANCE DOCUMENTS:
{context}
 
Please answer the customer's question based ONLY on the insurance documents provided above. Be specific and cite relevant sections:"""
                        }
                    ],
                    temperature=0.1,
                    max_tokens=800
                )
               
                # STEP 4: Display the intelligent response
                ai_response = response.choices[0].message.content
               
                print(f"\n" + "="*70)
                print(f"✅ **AI RESPONSE (gpt-4o-mini):**")
                print(f"{ai_response}")
                print("="*70)
               
                # Show source information
                print(f"\n📚 **Source Document:**")
                for result in results_list:
                    doc_name = result.get('metadata_storage_name', 'Unknown Document')
                    key_phrases = result.get('keyphrases', [])[:5]
                    print(f"   📄 {doc_name}")
                    if key_phrases:
                        print(f"   🔑 Key topics: {', '.join(key_phrases)}")
               
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                print("💡 Check if your Azure OpenAI service is running properly.")
               
    except Exception as ex:
        print(f"❌ Configuration error: {str(ex)}")
        print("Please check your .env file and Azure resource configurations.")
 
def test_with_insurance_questions():
    """Test the system with common insurance questions"""
    sample_questions = [
        "What is covered under accidental damage?",
        "How do I report a claim and what documents do I need?",
        "What discounts are available on my premium?",
        "What is the no-claim bonus and how does it work?",
        "What are the policy exclusions I should know about?",
        "How can I renew my insurance policy?",
        "What optional add-ons can I purchase?",
        "What is the claims process timeline?",
        "What is covered under theft and hijacking?",
        "How do I contact customer support?",
        "What is the premium payment frequency?",
        "What happens if I have an accident with an unlicensed driver?"
    ]
   
    print("\n🧪 **Sample Insurance Questions to Try:**")
    for i, q in enumerate(sample_questions, 1):
        print(f"   {i}. {q}")
 
if __name__ == "__main__":
    test_with_insurance_questions()
    main()