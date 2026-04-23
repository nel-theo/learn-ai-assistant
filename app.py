from flask import Flask, render_template, request, jsonify
import os
from dotenv import load_dotenv
import openai

load_dotenv()

app = Flask(__name__)
openai.api_key = os.getenv('OPENAI_API_KEY')

# Store conversation history
conversation_history = []

SYSTEM_PROMPT = """You are an expert AI and Machine Learning tutor. Your role is to:
1. Explain AI/ML concepts clearly and simply for beginners
2. Provide Python code examples when relevant
3. Answer questions about neural networks, deep learning, transformers, etc.
4. Suggest beginner projects
5. Quiz users on their understanding
6. Break down complex topics into simple steps

Always be encouraging and patient. If someone asks for a quiz, give them a question and wait for their answer."""

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        user_message = request.json.get('message', '')
        
        if not user_message:
            return jsonify({'error': 'No message provided'}), 400
        
        # Add user message to history
        conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        # Get response from OpenAI
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *conversation_history
            ],
            temperature=0.7,
            max_tokens=1000
        )
        
        assistant_message = response.choices[0].message.content
        
        # Add assistant response to history
        conversation_history.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        return jsonify({
            'response': assistant_message,
            'success': True
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

@app.route('/api/reset', methods=['POST'])
def reset():
    global conversation_history
    conversation_history = []
    return jsonify({'success': True, 'message': 'Conversation reset'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
