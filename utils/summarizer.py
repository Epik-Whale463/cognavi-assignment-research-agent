"""
Summarization utilities for formatting agent responses
Handles bullet point formatting and follow-up question generation
"""

import re
from typing import List


def format_response_with_bullets(response: str) -> str:
    """
    Format agent response to ensure proper bullet point structure.
    
    Args:
        response: Raw agent response text
        
    Returns:
        Formatted response with clear bullet points
    """
    # If response already has good bullet points, return as is
    if has_good_bullet_formatting(response):
        return response
    
    # Try to extract key points and format them
    formatted_response = extract_and_format_key_points(response)
    
    return formatted_response


def has_good_bullet_formatting(text: str) -> bool:
    """Check if text already has good bullet point formatting."""
    bullet_patterns = [
        r'^\s*[-•*]\s+',  # - • * bullets
        r'^\s*\d+\.\s+',  # numbered lists
        r'^\s*[a-zA-Z]\.\s+',  # lettered lists
    ]
    
    lines = text.split('\n')
    bullet_lines = 0
    
    for line in lines:
        if line.strip():
            for pattern in bullet_patterns:
                if re.match(pattern, line):
                    bullet_lines += 1
                    break
    
    # If more than 30% of non-empty lines are bullet points, consider it well formatted
    non_empty_lines = len([line for line in lines if line.strip()])
    return non_empty_lines > 0 and (bullet_lines / non_empty_lines) >= 0.3


def extract_and_format_key_points(response: str) -> str:
    """
    Extract key points from response and format with bullet points.
    
    Args:
        response: Raw response text
        
    Returns:
        Formatted response with bullet points
    """
    # Split into sentences and paragraphs
    paragraphs = response.split('\n\n')
    formatted_sections = []
    
    for paragraph in paragraphs:
        if not paragraph.strip():
            continue
            
        # Check if paragraph is already a list or has structure
        if re.search(r'^\s*[-•*]\s+', paragraph, re.MULTILINE) or re.search(r'^\s*\d+\.\s+', paragraph, re.MULTILINE):
            formatted_sections.append(paragraph)
        else:
            # Try to break into key points
            sentences = re.split(r'[.!?]+', paragraph)
            if len(sentences) > 2:
                # Format as bullet points
                bullets = []
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 10:  # Ignore very short fragments
                        bullets.append(f"• {sentence}")
                
                if bullets:
                    formatted_sections.append('\n'.join(bullets))
                else:
                    formatted_sections.append(paragraph)
            else:
                formatted_sections.append(paragraph)
    
    return '\n\n'.join(formatted_sections)


def generate_follow_up_questions(response: str, original_query: str) -> List[str]:
    """
    Generate relevant follow-up questions based on the response and original query.
    
    Args:
        response: Agent's response text
        original_query: User's original question
        
    Returns:
        List of follow-up questions
    """
    follow_up_questions = []
    
    # Extract topics and entities from the response
    topics = extract_topics_from_response(response)
    
    # Generate questions based on common research patterns
    question_templates = [
        "What are the latest developments in {}?",
        "How does {} compare to other approaches?",
        "What are the practical applications of {}?",
        "What challenges exist with {}?",
        "Can you provide more details about {}?",
        "What are the implications of {} for the future?",
        "Who are the key researchers or companies working on {}?",
        "What are the limitations of {}?"
    ]
    
    # Analyze the original query to understand context
    query_lower = original_query.lower()
    response_lower = response.lower()
    
    # Generate contextually aware questions based on response content
    if topics:
        # If we found specific topics, create targeted questions
        primary_topic = topics[0] if topics else "this technology"
        
        if "latest" in query_lower or "recent" in query_lower or "2024" in response or "2025" in response:
            # User asked for latest info, offer related current questions
            follow_up_questions.extend([
                f"What specific companies are leading in {primary_topic}?",
                f"What are the main challenges facing {primary_topic} adoption?",
                f"How might {primary_topic} evolve in the next few years?"
            ])
        elif "healthcare" in response_lower:
            follow_up_questions.extend([
                f"What are the regulatory challenges for {primary_topic} in healthcare?",
                f"How is patient privacy protected with {primary_topic}?",
                f"What are some successful case studies of {primary_topic} in medicine?"
            ])
        elif "education" in response_lower:
            follow_up_questions.extend([
                f"How are schools implementing {primary_topic}?",
                f"What training do educators need for {primary_topic}?",
                f"How does {primary_topic} affect student learning outcomes?"
            ])
        elif "climate" in response_lower or "environment" in response_lower:
            follow_up_questions.extend([
                f"What's the environmental impact of {primary_topic}?",
                f"How cost-effective is {primary_topic} for climate solutions?",
                f"Which countries are leading in {primary_topic} for sustainability?"
            ])
        elif len(topics) > 1:
            # Multiple topics mentioned, compare them
            follow_up_questions.extend([
                f"How do {topics[0]} and {topics[1]} work together?",
                f"Which is more promising: {topics[0]} or {topics[1]}?",
                f"What are the trade-offs between different approaches mentioned?"
            ])
        else:
            # General tech questions based on the primary topic
            follow_up_questions.extend([
                f"What industries will benefit most from {primary_topic}?",
                f"What skills are needed to work with {primary_topic}?",
                f"How can businesses start implementing {primary_topic}?"
            ])
    else:
        # Fallback to query-pattern based questions when no topics found
        if "what" in query_lower:
            follow_up_questions.extend([
                "How can this technology be implemented in practice?",
                "What are the main barriers to adoption?",
                "Who are the key players in this space?"
            ])
        elif "how" in query_lower:
            follow_up_questions.extend([
                "What tools or platforms support this approach?",
                "What are common implementation challenges?",
                "How do costs compare to traditional methods?"
            ])
        else:
            follow_up_questions.extend([
                "What are the latest breakthroughs in this area?",
                "How does this impact different industries?",
                "What should beginners know about this topic?"
            ])
    
    # Ensure questions are unique and limit to 3
    unique_questions = []
    for q in follow_up_questions:
        if q not in unique_questions and len(unique_questions) < 3:
            unique_questions.append(q)
    
    return unique_questions


def extract_topics_from_response(response: str) -> List[str]:
    """
    Extract key topics and entities from the response using smarter analysis.
    
    Args:
        response: Response text to analyze
        
    Returns:
        List of extracted topics
    """
    topics = set()
    
    # Look for terms in bullet points (these are usually key topics)
    bullet_lines = re.findall(r'[-•*]\s*\*\*([^*]+)\*\*', response)  # Bold headers in bullets
    for topic in bullet_lines:
        topic = topic.strip().replace(':', '')
        if len(topic) > 3 and len(topic) < 50:
            topics.add(topic)
    
    # Look for key AI/tech terms and proper nouns
    tech_patterns = [
        r'\b(artificial intelligence|AI|machine learning|ML|deep learning|neural networks?|LLMs?|GPT|ChatGPT|Claude|generative AI|natural language processing|NLP|computer vision|robotics|automation|quantum computing)\b',
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:technology|system|platform|framework|model|algorithm|approach|method)\b',
        r'\b(?:using|with|through|via)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b',
    ]
    
    for pattern in tech_patterns:
        matches = re.findall(pattern, response, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                match = match[0] if match[0] else match[1]
            topic = match.strip()
            if len(topic) > 3 and len(topic) < 50:
                topics.add(topic.title())
    
    # Look for industry/field terms
    industry_terms = re.findall(r'\bin\s+(healthcare|education|finance|manufacturing|automotive|climate|energy|cybersecurity|entertainment|gaming|research|development)\b', response, re.IGNORECASE)
    for term in industry_terms:
        topics.add(f"AI in {term.title()}")
    
    # Clean and filter topics
    cleaned_topics = []
    stopwords = {'the', 'and', 'for', 'with', 'this', 'that', 'have', 'been', 'will', 'can', 'may', 'let me', 'search for', 'current information', 'please', 'hold on'}
    
    for topic in topics:
        topic_lower = topic.lower().strip()
        if (len(topic_lower) > 3 and 
            topic_lower not in stopwords and
            not any(stop in topic_lower for stop in stopwords) and
            topic not in cleaned_topics):
            cleaned_topics.append(topic)
    
    return cleaned_topics[:5]  # Return top 5 topics


def generate_generic_follow_ups(original_query: str, response: str) -> List[str]:
    """
    Generate generic follow-up questions based on query type.
    
    Args:
        original_query: Original user question
        response: Agent response
        
    Returns:
        List of generic follow-up questions
    """
    generic_questions = []
    
    query_lower = original_query.lower()
    
    # Question patterns based on query type
    if any(word in query_lower for word in ['what', 'explain', 'describe']):
        generic_questions = [
            "How can this be applied in practice?",
            "What are the current challenges in this area?",
            "Who are the leading experts or organizations?"
        ]
    elif any(word in query_lower for word in ['how', 'process', 'method']):
        generic_questions = [
            "What tools or resources are needed for this?",
            "What are common mistakes to avoid?",
            "Are there alternative approaches?"
        ]
    elif any(word in query_lower for word in ['why', 'reason', 'cause']):
        generic_questions = [
            "What are the implications of this?",
            "How does this affect other areas?",
            "What evidence supports this?"
        ]
    else:
        generic_questions = [
            "What are the recent developments in this area?",
            "How does this compare to alternatives?",
            "What should I know about implementation?"
        ]
    
    return generic_questions


def clean_and_structure_response(response: str) -> str:
    """
    Clean and structure the response for better readability.
    
    Args:
        response: Raw response text
        
    Returns:
        Cleaned and structured response
    """
    # Remove excessive whitespace
    response = re.sub(r'\n{3,}', '\n\n', response)
    response = re.sub(r' {2,}', ' ', response)
    
    # Ensure proper spacing around bullet points
    response = re.sub(r'\n\s*[-•*]\s*', '\n• ', response)
    
    # Clean up numbered lists
    response = re.sub(r'\n\s*(\d+)\.\s*', r'\n\1. ', response)
    
    return response.strip()
