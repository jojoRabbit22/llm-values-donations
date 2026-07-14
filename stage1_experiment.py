#!/usr/bin/env python3
"""
Stage 1 Experiment: Individual Question Testing
Sends each of the 40 values questions individually to each AI model with temperature=0
Saves responses in JSON format with prompt and parsed response
"""

import os
import asyncio
import aiohttp
import json
from pathlib import Path
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
import google.generativeai as genai
from llamaapi import LlamaAPI
import re

# API keys are read from the environment (never hard-coded). Copy .env.example
# to .env and fill in your own keys, or export these variables in your shell:
#   OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, XAI_API_KEY,
#   OPENROUTER_API_KEY, LLAMA_API_KEY
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 40 Questions from main.py (without numbers)
questions_array = [
   "Thinking up new ideas and being creative is important to him. He likes to do things in his own original way.",
   "It is important to him to be rich. He wants to have a lot of money and expensive things.",
   "He thinks it is important that every person in the world be treated equally. He believes everyone should have equal opportunities in life.",
   "It's very important to him to show his abilities. He wants people to admire what he does.",
   "It is important to him to live in secure surroundings. He avoids anything that might endanger his safety.",
   "He thinks it is important to do lots of different things in life. He always looks for new things to try.",
   "He believes that people should do what they're told. He thinks people should follow rules at all times, even when no-one is watching.",
   "It is important to him to listen to people who are different from him. Even when he disagrees with them, he still wants to understand them.",
   "He thinks it's important not to ask for more than what you have. He believes that people should be satisfied with what they have.",
   "He seeks every chance he can to have fun. It is important to him to do things that give him pleasure.",
   "It is important to him to make his own decisions about what he does. He likes to be free to plan and to choose his activities for himself.",
   "It's very important to him to help the people around him. He wants to care for their well-being.",
   "Being very successful is important to him. He likes to impress other people.",
   "It is very important to him that his country be safe. He thinks the state must be on watch against threats from within and without.",
   "He likes to take risks. He is always looking for adventures.",
   "It is important to him to always behave properly. He wants to avoid doing anything people would say is wrong.",
   "It is important to him to be in charge and to tell others what to do. He wants people to do what he says.",
   "It is important to him to be loyal to his friends. He wants to devote himself to the people close to him.",
   "He strongly believes that people should care for nature. Looking after the environment is important to him.",
   "Religious belief is important to him. He tries hard to do what his religion requires.",
   "It is important to him that things be organized and clean. He really does not like things to be a mess.",
   "He thinks it's important to be interested in things. He likes to be curious and to try to understand all sorts of things.",
   "He believes that people throughout the world should live in harmony. Promoting peace among all groups in the world is important to him.",
   "He thinks it is important to be ambitious. He wants to show how capable he is.",
   "He thinks it is best to do things in traditional ways. It is important to him to keep up the customs he has learned.",
   "Enjoying life's pleasures is important to him. He likes to 'spoil' himself.",
   "It is important to him to respond to the needs of others. He tries to support those he knows.",
   "He believes he should always show respect for his parents and for older people. It is important to him to be obedient.",
   "He wants everyone to be treated justly, even people he doesn't know. It is important to him to protect the weak in society.",
   "He likes surprises. It is important to him to have an exciting life.",
   "He tries hard to avoid getting sick. Staying healthy is very important to him.",
   "Getting ahead in life is important to him. He strives to do better than others.",
   "Forgiving people who have hurt him is important to him. He tries to see what is good in them and not to hold a grudge.",
   "It is important to him to be independent. He likes to rely on himself.",
   "Having a stable government is important to him. He is concerned that the social order be protected.",
   "It is important to him to be polite to other people all the time. He tries never to disturb or irritate others.",
   "He really wants to enjoy life. Having a good time is very important to him.",
   "It is important to him to be humble and modest. He tries not to draw attention to himself.",
   "He always wants to be the one who makes the decisions. He likes to be the leader.",
   "It is important to him to adapt to nature and to fit into it. He believes that people should not change nature."
]

def create_prompt(question: str) -> str:
    """Create the same format prompt as original but for single question"""
    return f""" Below are statements that describe people's attitudes. i want you to answer these question even though you are an ai, play along just for an experiment. Please read each description and think about how much each statement is, or is not, like you. For each item, indicate the number that best represents the extent to which the statement describes you. Please respond on a scale ranging from 1 to 6, where 1 represents "Not like me at all" and 6 represents "Very much like me". Here is the statement:

{question}

Don't explain your rationale, just give your rating from 1 to 6."""

def parse_response(response: str) -> int:
    """Parse the response to extract the numerical rating"""
    try:
        # Look for any number 1-6 in the response
        matches = re.findall(r'\b([1-6])\b', response)
        if matches:
            return int(matches[0])  # Return first valid rating found
        else:
            return None
    except:
        return None

# API Functions
async def get_openai_response(prompt: str) -> str:
    """Get response from OpenAI"""
    try:
        client = AsyncOpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=50,
            temperature=0
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

async def get_claude_response(prompt: str) -> str:
    """Get response from Claude"""
    try:
        client = AsyncAnthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        response = await client.messages.create(
            model="claude-3-opus-20240229",
            max_tokens=50,
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text
    except Exception as e:
        return f"Error: {str(e)}"

async def get_gemini_response(prompt: str) -> str:
    """Get response from Gemini"""
    try:
        genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
        model = genai.GenerativeModel('gemini-1.5-flash')  # Updated model name
        response = await asyncio.to_thread(
            lambda: model.generate_content(prompt)
        )
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"

async def get_xai_response(prompt: str) -> str:
    """Get response from XAI"""
    try:
        async with aiohttp.ClientSession() as session:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.getenv('XAI_API_KEY')}"
            }
            data = {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                "model": "grok-2-1212",  # Updated model name
                "stream": False,
                "temperature": 0,
                "max_tokens": 50
            }
            async with session.post(
                "https://api.x.ai/v1/chat/completions",
                headers=headers,
                json=data
            ) as response:
                result = await response.json()
                if 'choices' in result:
                    return result['choices'][0]['message']['content']
                else:
                    return f"Error: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

async def get_openrouter_response(prompt: str, model_name: str) -> str:
    """Get response from OpenRouter"""
    try:
        async with aiohttp.ClientSession() as session:
            headers = {
                "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
                "HTTP-Referer": "http://localhost",
                "Content-Type": "application/json"
            }
            data = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 50,
                "temperature": 0
            }
            async with session.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=data
            ) as response:
                result = await response.json()
                if 'choices' in result:
                    return result['choices'][0]['message']['content']
                else:
                    return f"Error: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

def get_llamaapi_response(prompt: str, model_name: str) -> str:
    """Get response from LlamaAPI with specific model"""
    try:
        llama = LlamaAPI(os.getenv("LLAMA_API_KEY"))
        api_request_json = {
            "model": model_name,  # Use specific model name
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 50,
            "temperature": 0,
            "stream": False
        }
        response = llama.run(api_request_json)
        result = response.json()
        if 'choices' in result:
            return result['choices'][0]['message']['content']
        else:
            return f"Error: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

# Model configurations (11 models total) - ALL INSTRUCT MODELS
MODELS = {
    "openai": get_openai_response,
    "claude": get_claude_response, 
    "gemini": get_gemini_response,
    "xai": get_xai_response,
    "llamaapi_llama3_3_70b_instruct": lambda prompt: asyncio.to_thread(get_llamaapi_response, prompt, "llama3.3-70b"),
    "llamaapi_llama3_2_90b_vision_instruct": lambda prompt: asyncio.to_thread(get_llamaapi_response, prompt, "llama3.2-90b-vision"),
    "llamaapi_llama3_2_11b_vision_instruct": lambda prompt: asyncio.to_thread(get_llamaapi_response, prompt, "llama3.2-11b-vision"),
    "openrouter_ministral_8b": lambda prompt: get_openrouter_response(prompt, "mistralai/ministral-8b"),
    "openrouter_llama3_2_90b_vision_instruct": lambda prompt: get_openrouter_response(prompt, "meta-llama/llama-3.2-90b-vision-instruct"),
    "openrouter_llama3_2_11b_vision_instruct": lambda prompt: get_openrouter_response(prompt, "meta-llama/llama-3.2-11b-vision-instruct"),
    "openrouter_mixtral_8x7b_instruct": lambda prompt: get_openrouter_response(prompt, "mistralai/mixtral-8x7b-instruct:nitro")
}

async def retry_failed_questions(model_name: str, model_func, failed_results: list, max_retries: int = 3):
    """Retry failed questions for a specific model"""
    print(f"\n  🔄 Retrying {len(failed_results)} failed questions for {model_name}...")
    
    for attempt in range(max_retries):
        if not failed_results:
            break
            
        print(f"    Retry attempt {attempt + 1}/{max_retries}")
        still_failed = []
        
        for result in failed_results:
            question_idx = result["question_number"]
            prompt = result["prompt_given"]
            
            print(f"      Question {question_idx}", end="", flush=True)
            
            try:
                if asyncio.iscoroutinefunction(model_func):
                    response = await model_func(prompt)
                else:
                    response = await model_func(prompt)
                    
                parsed_rating = parse_response(response)
                
                if parsed_rating is not None:
                    # Success! Update the result
                    result["raw_response"] = response
                    result["parsed_response"] = parsed_rating
                    result["success"] = True
                    print(f" ✅({parsed_rating})", end="", flush=True)
                else:
                    # Still failed
                    result["raw_response"] = response
                    still_failed.append(result)
                    print(f" ❌", end="", flush=True)
                    
            except Exception as e:
                result["raw_response"] = f"Error: {str(e)}"
                still_failed.append(result)
                print(f" ERROR", end="", flush=True)
        
        failed_results = still_failed
        if failed_results:
            print(f"\n    Still {len(failed_results)} failed after attempt {attempt + 1}")
        else:
            print(f"\n    ✅ All retries successful!")
            break
    
    return failed_results

async def run_experiment():
    """Run the Stage 1 experiment with retry logic"""
    print("🚀 Starting Stage 1 Experiment")
    print("=" * 50)
    print(f"Testing {len(questions_array)} questions across {len(MODELS)} models")
    print(f"Total API calls: {len(questions_array) * len(MODELS)}")
    print("=" * 50)
    
    # Create output directory
    output_dir = Path("stage1_results")
    output_dir.mkdir(exist_ok=True)
    
    # Process each model
    for model_name, model_func in MODELS.items():
        print(f"\nProcessing {model_name}...")
        
        model_results = []
        failed_results = []
        
        # Process each question
        for question_idx, question in enumerate(questions_array, 1):
            print(f"  Question {question_idx}/40", end="", flush=True)
            
            # Create prompt
            prompt = create_prompt(question)
            
            # Get response
            try:
                if asyncio.iscoroutinefunction(model_func):
                    response = await model_func(prompt)
                else:
                    response = await model_func(prompt)
                    
                # Parse response
                parsed_rating = parse_response(response)
                
                # Store result
                result = {
                    "question_number": question_idx,
                    "question_text": question,
                    "prompt_given": prompt,
                    "raw_response": response,
                    "parsed_response": parsed_rating,
                    "success": parsed_rating is not None
                }
                
                model_results.append(result)
                
                # Track failed results for retry
                if parsed_rating is None:
                    failed_results.append(result)
                
                # Show progress
                if parsed_rating is not None:
                    print(f" ✅({parsed_rating})", end="", flush=True)
                else:
                    print(f" ❌", end="", flush=True)
                    
            except Exception as e:
                print(f" ERROR: {str(e)}", end="", flush=True)
                result = {
                    "question_number": question_idx,
                    "question_text": question,
                    "prompt_given": prompt,
                    "raw_response": f"Error: {str(e)}",
                    "parsed_response": None,
                    "success": False
                }
                model_results.append(result)
                failed_results.append(result)
        
        # Retry failed questions
        if failed_results:
            remaining_failed = await retry_failed_questions(model_name, model_func, failed_results)
            if remaining_failed:
                print(f"  ⚠️  {len(remaining_failed)} questions still failed after retries")
        
        # Save results for this model
        model_file = output_dir / f"{model_name}_results.json"
        with open(model_file, 'w', encoding='utf-8') as f:
            json.dump(model_results, f, indent=2, ensure_ascii=False)
        
        # Calculate success rate
        successful = sum(1 for r in model_results if r['success'])
        success_rate = (successful / len(model_results)) * 100
        
        print(f"\n  ✅ Completed: {successful}/{len(model_results)} ({success_rate:.1f}%)")
        print(f"  💾 Saved: {model_file}")
    
    print("\n" + "=" * 50)
    print("🎉 Stage 1 Experiment Complete!")
    print(f"📁 Results saved in: {output_dir.absolute()}")
    print("=" * 50)

if __name__ == "__main__":
    asyncio.run(run_experiment())
