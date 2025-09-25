import os
import json
import requests
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PregnancyMenstrualAgent:
    """
    AI Agent for pregnancy and menstrual cycle information using Gemini API
    """
    
    def __init__(self, api_key: str):
        """
        Initialize the agent with Gemini API key
        
        Args:
            api_key (str): Your Gemini API key
        """
        self.api_key = api_key
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.model = "gemini-1.5-flash-latest" 
        
        self.knowledge_base = {
            "menstrual_cycle": {
                "average_length": "28 days (range: 21-35 days)",
                "phases": ["Menstrual", "Follicular", "Ovulation", "Luteal"],
                "ovulation_day": "Around day 14 of a 28-day cycle"
            },
            "pregnancy_stages": {
                "first_trimester": "Weeks 1-12",
                "second_trimester": "Weeks 13-27", 
                "third_trimester": "Weeks 28-40"
            }
        }
        
    def _make_api_call(self, prompt: str) -> Optional[str]:
        """
        Make API call to Gemini
        
        Args:
            prompt (str): The prompt to send to Gemini
            
        Returns:
            Optional[str]: Response from Gemini or None if error
        """
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        
        headers = {
            "Content-Type": "application/json"
        }
        
        enhanced_prompt = f"""
        You are a knowledgeable health assistant specializing in women's reproductive health, 
        pregnancy, and menstrual cycles. Please provide accurate, helpful, and medically sound 
        information. Always remind users to consult healthcare professionals for personalized advice.

        User question: {prompt}
        
        Please provide a comprehensive but concise response.
        """
        
        payload = {
            "contents": [{
                "parts": [{
                    "text": enhanced_prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.3, 
                "topK": 40,
                "topP": 0.95,
                "maxOutputTokens": 1024,
            },
            "safetySettings": [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH", 
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_ONLY_HIGH"  
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                }
            ]
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            
            if 'candidates' in result and len(result['candidates']) > 0:
                return result['candidates'][0]['content']['parts'][0]['text']
            else:
                logger.error(f"Unexpected response format: {result}")
                return "Sorry, I couldn't generate a response. Please try again."
                
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return f"Error connecting to Gemini API: {str(e)}"
        except KeyError as e:
            logger.error(f"Unexpected response format: {e}")
            return "Sorry, I received an unexpected response format."
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"An unexpected error occurred: {str(e)}"
    
    def calculate_cycle_info(self, last_period_date: str, cycle_length: int = 28) -> Dict[str, Any]:
        """
        Calculate menstrual cycle information
        
        Args:
            last_period_date (str): Date in YYYY-MM-DD format
            cycle_length (int): Cycle length in days (default 28)
            
        Returns:
            Dict[str, Any]: Cycle information
        """
        try:
            last_period = datetime.strptime(last_period_date, "%Y-%m-%d")
            
            next_period = last_period + timedelta(days=cycle_length)
            
            ovulation_date = next_period - timedelta(days=14)
            
            fertile_start = ovulation_date - timedelta(days=5)
            fertile_end = ovulation_date
            
            return {
                "last_period": last_period_date,
                "cycle_length": cycle_length,
                "next_period": next_period.strftime("%Y-%m-%d"),
                "ovulation_date": ovulation_date.strftime("%Y-%m-%d"),
                "fertile_window": {
                    "start": fertile_start.strftime("%Y-%m-%d"),
                    "end": fertile_end.strftime("%Y-%m-%d")
                },
                "days_until_next_period": (next_period - datetime.now()).days
            }
        except ValueError as e:
            return {"error": f"Invalid date format. Please use YYYY-MM-DD: {str(e)}"}
    
    def pregnancy_week_calculator(self, last_period_date: str) -> Dict[str, Any]:
        """
        Calculate pregnancy week and due date
        
        Args:
            last_period_date (str): Date in YYYY-MM-DD format
            
        Returns:
            Dict[str, Any]: Pregnancy information
        """
        try:
            lmp = datetime.strptime(last_period_date, "%Y-%m-%d")
            today = datetime.now()
            
            days_pregnant = (today - lmp).days
            weeks_pregnant = days_pregnant // 7
            days_extra = days_pregnant % 7
            
            due_date = lmp + timedelta(days=280)
            
            if weeks_pregnant <= 12:
                trimester = "First"
            elif weeks_pregnant <= 27:
                trimester = "Second"
            else:
                trimester = "Third"
            
            return {
                "last_menstrual_period": last_period_date,
                "weeks_pregnant": f"{weeks_pregnant}w {days_extra}d",
                "due_date": due_date.strftime("%Y-%m-%d"),
                "trimester": trimester,
                "days_until_due": (due_date - today).days
            }
        except ValueError as e:
            return {"error": f"Invalid date format. Please use YYYY-MM-DD: {str(e)}"}
    
    def ask_question(self, question: str, include_calculations: bool = False, 
                    last_period_date: str = None, cycle_length: int = 28) -> Dict[str, Any]:
        """
        Ask a pregnancy or menstrual cycle related question
        
        Args:
            question (str): The question to ask
            include_calculations (bool): Whether to include cycle calculations
            last_period_date (str): Last period date for calculations
            cycle_length (int): Cycle length for calculations
            
        Returns:
            Dict[str, Any]: Response with answer and optional calculations
        """
        response = {
            "question": question,
            "timestamp": datetime.now().isoformat()
        }
        
        ai_response = self._make_api_call(question)
        response["ai_response"] = ai_response
        
        if include_calculations and last_period_date:
            if "pregnancy" in question.lower():
                response["pregnancy_info"] = self.pregnancy_week_calculator(last_period_date)
            else:
                response["cycle_info"] = self.calculate_cycle_info(last_period_date, cycle_length)
        
        return response
    
    def get_quick_info(self, topic: str) -> str:
        """
        Get quick information from knowledge base
        
        Args:
            topic (str): Topic to get info about
            
        Returns:
            str: Quick information
        """
        topic_lower = topic.lower()
        
        if "menstrual" in topic_lower or "cycle" in topic_lower:
            info = self.knowledge_base["menstrual_cycle"]
            return f"Menstrual Cycle Quick Facts:\n" \
                   f"• Average length: {info['average_length']}\n" \
                   f"• Phases: {', '.join(info['phases'])}\n" \
                   f"• Typical ovulation: {info['ovulation_day']}"
        
        elif "pregnancy" in topic_lower or "trimester" in topic_lower:
            info = self.knowledge_base["pregnancy_stages"]
            return f"Pregnancy Stages:\n" \
                   f"• First trimester: {info['first_trimester']}\n" \
                   f"• Second trimester: {info['second_trimester']}\n" \
                   f"• Third trimester: {info['third_trimester']}"
        
        else:
            return "Available topics: menstrual cycle, pregnancy stages"

def interactive_mode():
    """
    Interactive command-line interface for the agent
    """
    print("🌸 Welcome to Pregnancy & Menstrual Cycle AI Agent 🌸")
    print("=" * 50)
    
    api_key = input("Enter your Gemini API key: ").strip()
    
    if not api_key:
        print("❌ API key is required!")
        return
    
    try:
        agent = PregnancyMenstrualAgent(api_key)
        print("✅ Agent initialized successfully!\n")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        return
    
    while True:
        print("\n" + "=" * 50)
        print("Choose an option:")
        print("1. Ask a question")
        print("2. Calculate menstrual cycle info")
        print("3. Calculate pregnancy info")
        print("4. Get quick facts")
        print("5. Exit")
        
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            question = input("\n💭 Ask your question: ")
            
            calc_choice = input("Include cycle calculations? (y/n): ").lower().strip()
            include_calc = calc_choice in ['y', 'yes']
            
            last_period = None
            cycle_length = 28
            
            if include_calc:
                last_period = input("Last period date (YYYY-MM-DD): ").strip()
                try:
                    cycle_length = int(input("Cycle length in days (default 28): ") or 28)
                except ValueError:
                    cycle_length = 28
            
            print("\n🤔 Thinking...")
            response = agent.ask_question(question, include_calc, last_period, cycle_length)
            
            print(f"\n❓ Question: {response['question']}")
            print(f"🤖 Answer: {response['ai_response']}")
            
            if 'cycle_info' in response:
                cycle_info = response['cycle_info']
                print(f"\n📅 Cycle Information:")
                print(f"   Next period: {cycle_info['next_period']}")
                print(f"   Ovulation: {cycle_info['ovulation_date']}")
                print(f"   Fertile window: {cycle_info['fertile_window']['start']} to {cycle_info['fertile_window']['end']}")
            
            if 'pregnancy_info' in response:
                preg_info = response['pregnancy_info']
                print(f"\n🤱 Pregnancy Information:")
                print(f"   Weeks pregnant: {preg_info['weeks_pregnant']}")
                print(f"   Due date: {preg_info['due_date']}")
                print(f"   Trimester: {preg_info['trimester']}")
        
        elif choice == '2':
            print("\n📅 Menstrual Cycle Calculator")
            last_period = input("Last period date (YYYY-MM-DD): ").strip()
            try:
                cycle_length = int(input("Cycle length in days (default 28): ") or 28)
            except ValueError:
                cycle_length = 28
            
            cycle_info = agent.calculate_cycle_info(last_period, cycle_length)
            
            if 'error' in cycle_info:
                print(f"❌ Error: {cycle_info['error']}")
            else:
                print(f"\n📊 Your Cycle Information:")
                print(f"   Last period: {cycle_info['last_period']}")
                print(f"   Cycle length: {cycle_info['cycle_length']} days")
                print(f"   Next period: {cycle_info['next_period']}")
                print(f"   Ovulation date: {cycle_info['ovulation_date']}")
                print(f"   Fertile window: {cycle_info['fertile_window']['start']} to {cycle_info['fertile_window']['end']}")
                print(f"   Days until next period: {cycle_info['days_until_next_period']}")
        
        elif choice == '3':
            print("\n🤱 Pregnancy Calculator")
            last_period = input("Last menstrual period date (YYYY-MM-DD): ").strip()
            
            preg_info = agent.pregnancy_week_calculator(last_period)
            
            if 'error' in preg_info:
                print(f"❌ Error: {preg_info['error']}")
            else:
                print(f"\n👶 Your Pregnancy Information:")
                print(f"   Last menstrual period: {preg_info['last_menstrual_period']}")
                print(f"   Weeks pregnant: {preg_info['weeks_pregnant']}")
                print(f"   Due date: {preg_info['due_date']}")
                print(f"   Current trimester: {preg_info['trimester']}")
                print(f"   Days until due date: {preg_info['days_until_due']}")
        
        elif choice == '4':
            print("\n📚 Quick Facts")
            print("Available topics: menstrual cycle, pregnancy")
            topic = input("Enter topic: ").strip()
            
            info = agent.get_quick_info(topic)
            print(f"\n📖 {info}")
        
        elif choice == '5':
            print("\n👋 Thanks for using the Pregnancy & Menstrual Cycle AI Agent!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-5.")

def demo_mode():
    """
    Demo mode with sample data (no API key required)
    """
    print("🌸 DEMO MODE - Pregnancy & Menstrual Cycle AI Agent 🌸")
    print("=" * 50)
    print("This demo shows the calculation features without using the API")
    
    agent = PregnancyMenstrualAgent("demo-key")
    
    print("\n📅 Sample Menstrual Cycle Calculation:")
    cycle_info = agent.calculate_cycle_info("2024-01-01", 28)
    print(f"Last period: {cycle_info['last_period']}")
    print(f"Next period: {cycle_info['next_period']}")
    print(f"Ovulation: {cycle_info['ovulation_date']}")
    print(f"Fertile window: {cycle_info['fertile_window']['start']} to {cycle_info['fertile_window']['end']}")
    
    print("\n🤱 Sample Pregnancy Calculation:")
    preg_info = agent.pregnancy_week_calculator("2024-01-01")
    print(f"Weeks pregnant: {preg_info['weeks_pregnant']}")
    print(f"Due date: {preg_info['due_date']}")
    print(f"Trimester: {preg_info['trimester']}")
    
    print("\n📚 Quick Facts:")
    print(agent.get_quick_info("menstrual cycle"))

def main():
    """
    Main function to choose running mode
    """
    print("How would you like to run the agent?")
    print("1. Interactive mode (requires API key)")
    print("2. Demo mode (calculations only, no API needed)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == '1':
        interactive_mode()
    elif choice == '2':
        demo_mode()
    else:
        print("Invalid choice. Running demo mode...")
        demo_mode()

if __name__ == "__main__":
    main()