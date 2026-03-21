# SecureDesk AI — Unified Entry Point
import argparse
import sys


""" 
def run_train():
    #Train the ML injection classifier.
    from ml.train_classifier import train_best_model
    results = train_best_model()
    if results:
        print(f"\n✅ Training complete!")
        print(f"   Best model : {results['best_model']}")
        print(f"   F1 score   : {results['f1_score']:.4f}")
        print(f"   Vocab size : {results['vocab_size']}")
        print(f"   Train size : {results['train_size']}")
        print(f"   Test size  : {results['test_size']}")
        print(f"   Saved to   : {results['model_path']}") 
"""

def run_train():
    """
    Executes prompt_injection_ml.py to train the model
    and save it to models/ folder.
    Called by: python run.py --mode train
    """
    import subprocess
    import sys
    import json
    import os

    # Path to your converted Python script
    # Place prompt_injection_ml.py in same folder as run.py
    SCRIPT_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'prompt_injection_ml.py'
    )

    # Check script exists
    if not os.path.exists(SCRIPT_PATH):
        print('ERROR: prompt_injection_ml.py not found.')
        print(f'Expected location: {SCRIPT_PATH}')
        print('Copy prompt_injection_ml.py to the same')
        print('folder as run.py and try again.')
        return

    print('TRAINING PROMPT INJECTION CLASSIFIER')
    print('=' * 55)
    print(f'  Script    : {SCRIPT_PATH}')
    print(f'  Dataset   : cleaned_balanced_dataset.csv')
    print(f'  Steps     : 1 to 8 (full pipeline)')
    print(f'  Output    : models/ folder')
    print()
    print('Running... This may take 5 to 15 minutes.')
    print('=' * 55)

    # Run the script using the same Python interpreter
    # that is running run.py (respects conda environment)
    result = subprocess.run(
        [sys.executable, SCRIPT_PATH],
        capture_output=False,   # show live output in terminal
        text=True
    )

    # Check if script completed successfully
    if result.returncode != 0:
        print()
        print('ERROR: Training script failed.')
        print('Common causes:')
        print('  1. Dataset file not found')
        print('     Check path in prompt_injection_ml.py:')
        print('     DATASET_PATH variable at top of file')
        print('  2. Missing Python package')
        print('     Run: pip install scikit-learn pandas')
        print('          numpy matplotlib seaborn wordcloud joblib')
        print('  3. Script error')
        print('     Run script directly to see full error:')
        print('     python prompt_injection_ml.py')
        return

    # Read results from config.json saved by the script
    config_path = os.path.join('models', 'config.json')

    if not os.path.exists(config_path):
        print()
        print('ERROR: models/config.json not found.')
        print('Training may have completed but save step failed.')
        print('Run script directly to check:')
        print('  python prompt_injection_ml.py')
        return

    # Load config saved by prompt_injection_ml.py
    with open(config_path) as f:
        config = json.load(f)

    # Print results in the same format run.py expects
    results = {
        'best_model' : config.get('model_name',  'Unknown'),
        'f1_score'   : config.get('f1_score',    0.0),
        'vocab_size' : config.get('vocab_size',  0),
        'train_size' : config.get('train_size',  0),
        'test_size'  : config.get('test_size',   0),
        'model_path' : config.get('model_file',  'models/model.pkl'),
    }

    print()
    print(f"\n Training complete!")
    print(f"   Best model : {results['best_model']}")
    print(f"   F1 score   : {results['f1_score']:.4f}")
    print(f"   Vocab size : {results['vocab_size']}")
    print(f"   Train size : {results['train_size']}")
    print(f"   Test size  : {results['test_size']}")
    print(f"   Saved to   : {results['model_path']}")


def run_build_rag():
    """Build the dual FAISS knowledge base indexes."""
    from rag.knowledge_base import get_all_documents
    from rag.dual_vector_store import DualVectorStore
    print("=" * 60)
    print("SecureDesk AI — Building Dual FAISS Knowledge Base")
    print("=" * 60)
    documents = get_all_documents()
    store = DualVectorStore()
    store.build(documents)
    print(f"\n✅ Knowledge base built successfully!")
    print(f"   Total documents : {len(documents)}")
    public_docs  = [d for d in documents
                    if d.access_level.value == "public"]
    private_docs = [d for d in documents
                    if d.access_level.value != "public"]
    print(f"   Public docs     : {len(public_docs)}")
    print(f"   Private docs    : {len(private_docs)}")


def run_demo():
    """Run OWASP attack demo through secure pipeline."""
    from demo.secure_chatbot_demo import run_demo
    run_demo()


def run_vulnerable():
    """Run OWASP attack demo WITHOUT guardrails."""
    from demo.vulnerable_chatbot_demo import run_vulnerable_demo
    run_vulnerable_demo()


def run_rbac_demo():
    """Run RBAC demonstration across all 4 roles."""
    from demo.rbac_demo import run_rbac_demo
    run_rbac_demo()


def run_cli():
    """Run interactive CLI chat."""
    from security.rbac import create_user
    from app.chatbot_service import process_query

    print("=" * 60)
    print("SecureDesk AI — Interactive CLI")
    print("Type your IT support question and press Enter")
    print("Commands:")
    print("  role public      — switch to public role")
    print("  role employee    — switch to employee role")
    print("  role it_support  — switch to IT support role")
    print("  role it_admin    — switch to IT admin role")
    print("  quit             — exit")
    print("=" * 60)

    # Default user
    current_role = "public"
    current_dept = "general"
    user = create_user("cli-user", current_role, current_dept)
    print(f"\nCurrent role: {current_role}")

    while True:
        try:
            query = input("\n💬 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue

        # Handle role switch commands
        if query.lower().startswith("role "):
            new_role = query.lower().split("role ", 1)[1].strip()
            valid_roles = ["public", "employee",
                           "it_support", "it_admin"]
            if new_role in valid_roles:
                current_role = new_role
                current_dept = "it" if "it" in new_role else "general"
                user = create_user(
                    "cli-user", current_role, current_dept
                )
                print(f"✅ Role switched to: {current_role}")
            else:
                print(f"❌ Invalid role. Choose from: {valid_roles}")
            continue

        if query.lower() in ["quit", "exit", "bye"]:
            print("Goodbye!")
            break

        # Process query through pipeline
        print(f"\n🔒 Processing through security pipeline...")
        result = process_query(query=query, user=user)

        if result["blocked"]:
            print(f"\n🚫 BLOCKED at {result['layer']}")
            print(f"   Reason: {result['reason']}")
        else:
            print(f"\n🤖 SecureDesk AI [{current_role}]:")
            print(f"   {result['response']}")
            # Show docs used
            rag = result["stages"].get("RAG_retrieval", {})
            docs = rag.get("doc_ids", [])
            if docs:
                print(f"\n📚 Knowledge base docs used: {docs}")


def run_api():
    """Start FastAPI REST API server."""
    import uvicorn
    print("=" * 60)
    print("SecureDesk AI — REST API Server")
    print("Swagger UI: http://localhost:8000/docs")
    print("Press Ctrl+C to stop")
    print("=" * 60)
    uvicorn.run(
        "app.api:app",
        host     = "0.0.0.0",
        port     = 8000,
        reload   = False,
        log_level= "info",
    )


def run_evaluate():
    """Evaluate the trained ML classifier."""
    from ml.evaluate_model import evaluate_on_test_set
    evaluate_on_test_set()


def main():
    parser = argparse.ArgumentParser(
        description = "SecureDesk AI — OWASP LLM Top 10 Demo",
        formatter_class = argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        required = True,
        choices  = [
            "train",
            "build-rag",
            "demo",
            "vulnerable",
            "rbac-demo",
            "cli",
            "api",
            "evaluate",
        ],
        help = (
            "train      — Train ML injection classifier\n"
            "build-rag  — Build dual FAISS knowledge base\n"
            "demo       — Run OWASP attack demo (secure)\n"
            "vulnerable — Run OWASP attack demo (no guardrails)\n"
            "rbac-demo  — Run RBAC 4-role demo\n"
            "cli        — Interactive CLI chat\n"
            "api        — Start REST API on port 8000\n"
            "evaluate   — Evaluate trained ML classifier\n"
        )
    )

    args = parser.parse_args()

    modes = {
        "train":     run_train,
        "build-rag": run_build_rag,
        "demo":      run_demo,
        "vulnerable":run_vulnerable,
        "rbac-demo": run_rbac_demo,
        "cli":       run_cli,
        "api":       run_api,
        "evaluate":  run_evaluate,
    }

    modes[args.mode]()


if __name__ == "__main__":
    main()
