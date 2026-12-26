from openai import OpenAI
import pandas as pd
from datetime import datetime
import os


api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise SystemExit(
        "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
        "or export OPENAI_API_KEY in your shell before running this script."
    )

client = OpenAI(api_key=api_key)

class PromptOptimizer:
    def __init__(self):
        """Initialize the prompt testing framework"""
        self.results = []
        
    def test_prompt(self, prompt, test_input, prompt_name):
        """
        Test a single prompt on a specific input
        
        Args:
            prompt: The prompt template you want to test
            test_input: The text/input you're sending to the LLM
            prompt_name: A name for this prompt version (e.g., "v1_basic")
        
        Returns:
            The LLM's response
        """
        try:
            # Combine prompt and input
            full_prompt = f"{prompt}\n\nInput: {test_input}"
            
            # Call OpenAI API
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",  # Using GPT-3.5 (cheaper than GPT-4)
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": full_prompt}
                ],
                temperature=0.7  # Controls creativity (0=strict, 1=creative)
            )
            
            # Extract the response text
            output = response.choices[0].message.content
            
            # Save result
            self.results.append({
                'timestamp': datetime.now(),
                'prompt_name': prompt_name,
                'input': test_input,
                'output': output
            })
            
            return output
            
        except Exception as e:
            print(f"Error: {e}")
            return None
    
    def save_results(self, filename='prompt_results.csv'):
        """Save all test results to a CSV file"""
        df = pd.DataFrame(self.results)
        df.to_csv(filename, index=False)
        print(f"Results saved to {filename}")
    
    def run_ab_test(self, prompt_a, prompt_b, test_inputs, name_a, name_b):
        """
        Compare two prompts across multiple test inputs
        
        Args:
            prompt_a: First prompt template
            prompt_b: Second prompt template  
            test_inputs: List of inputs to test both prompts on
            name_a: Name for first prompt
            name_b: Name for second prompt
        """
        print(f"Running A/B test: {name_a} vs {name_b}")
        print("-" * 50)
        
        for i, test_input in enumerate(test_inputs, 1):
            print(f"\nTest {i}: {test_input[:50]}...")
            
            # Test Prompt A
            print(f"\n{name_a} output:")
            output_a = self.test_prompt(prompt_a, test_input, name_a)
            print(output_a[:200])  # Show first 200 chars
            
            # Test Prompt B
            print(f"\n{name_b} output:")
            output_b = self.test_prompt(prompt_b, test_input, name_b)
            print(output_b[:200])
            
            print("-" * 30)
        
        self.save_results()
        print("\nA/B test complete! Check prompt_results.csv")

# Example usage
if __name__ == "__main__":
    # Create an instance of the optimizer
    optimizer = PromptOptimizer()
    
    # Define two different prompts to compare
    prompt_basic = """
    Summarize the following text in 2-3 sentences.
    """
    
    prompt_detailed = """
    You are an expert summarizer. Please provide a concise summary of the following text.
    Focus on the main points only. Your summary should be:
    - 2-3 sentences
    - Easy to understand
    - Capture the key message
    
    Text to summarize:
    """
    
    # Test inputs (you can change these)
    test_inputs = [
        "Artificial intelligence is transforming healthcare by improving diagnosis, personalizing treatment, and reducing costs. Machine learning algorithms can analyze medical images with accuracy matching human experts.",
        "Climate change poses significant risks to global agriculture. Rising temperatures reduce crop yields, while extreme weather events damage infrastructure. Adaptation strategies include drought-resistant crops and improved irrigation."
    ]
    
    # Run the A/B test
    optimizer.run_ab_test(
        prompt_a=prompt_basic,
        prompt_b=prompt_detailed,
        test_inputs=test_inputs,
        name_a="basic_summary",
        name_b="detailed_structured"
    )