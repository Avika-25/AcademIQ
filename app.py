from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from markupsafe import escape
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
import spacy
import random
from datetime import datetime, timedelta
import logging
import PyPDF2
from pptx import Presentation
from docx import Document
import os
import re
from collections import Counter, defaultdict
import time
import pdfplumber
import traceback
from sqlalchemy.dialects.sqlite import JSON

try:
    import pytesseract
    from PIL import Image
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False

logging.basicConfig(level=logging.INFO)

try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except Exception as e:
    logging.error(f"Failed to download NLTK data: {e}")
    raise

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///quizlab.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["10 per minute"],
    storage_uri="memory://"
)

try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    logging.error(f"Failed to load spaCy model: {e}")
    raise

class Quiz(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    questions = db.relationship('Question', backref='quiz', lazy=True, cascade='all, delete-orphan')

class Question(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey('quiz.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    options = db.Column(JSON, nullable=True)
    correct_answer = db.Column(db.Text, nullable=False)
    question_type = db.Column(db.String(50))

with app.app_context():
    db.create_all()

def detect_domain(text):
    sql_keywords = ['sql', 'database', 'table', 'query', 'join', 'select', 'constraint']
    os_keywords = ['process', 'scheduling', 'thread', 'cpu', 'operating system', 'deadlock', 'semaphore']
    
    text_lower = text.lower()
    sql_score = sum(1 for kw in sql_keywords if kw in text_lower)
    os_score = sum(1 for kw in os_keywords if kw in text_lower)
    
    if sql_score > os_score:
        return 'sql'
    elif os_score > sql_score:
        return 'os'
    return 'general'

def clean_text(text):
    """Thoroughly clean and normalize text"""
    if not text:
        return ''
    
    # Remove URLs and emails
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Fix common OCR/extraction errors
    text = re.sub(r'\bC\s+P\s+U\b', 'CPU', text, flags=re.IGNORECASE)
    text = re.sub(r'\bI\s+O\b', 'I/O', text, flags=re.IGNORECASE)
    
    # Remove page numbers and headers
    text = re.sub(r'\n\d+\n', '\n', text)
    text = re.sub(r'Page \d+', '', text, flags=re.IGNORECASE)
    
    return text.strip()

def extract_text_from_file(file):
    """Extract text from uploaded files"""
    try:
        filename = file.filename.lower()
        extracted_text = ''
        
        if filename.endswith('.pdf'):
            try:
                with pdfplumber.open(file) as pdf:
                    for page in pdf.pages[:15]:
                        page_text = page.extract_text()
                        if page_text:
                            extracted_text += page_text + '\n'
            except:
                file.seek(0)
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages[:15]:
                    extracted_text += page.extract_text() + '\n'
        
        elif filename.endswith(('.ppt', '.pptx')):
            prs = Presentation(file)
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, 'text'):
                        extracted_text += shape.text + '\n'
        
        elif filename.endswith(('.doc', '.docx')):
            doc = Document(file)
            for para in doc.paragraphs:
                extracted_text += para.text + '\n'
        
        elif filename.endswith('.txt'):
            extracted_text = file.read().decode('utf-8', errors='ignore')
        
        return clean_text(extracted_text) if extracted_text else None
    
    except Exception as e:
        logging.error(f"Error extracting text: {str(e)}")
        return None

class ImprovedQuestionGenerator:
    def __init__(self, question_type='mixed'):
        self.question_type = question_type
        self.text = ''
        self.sentences = []
        self.key_concepts = []
        self.stopwords = set(stopwords.words('english'))
        self.used_sentences = set()
        
    def generate_questions(self, text, num_questions=5):
        """Main entry point for question generation"""
        try:
            self.text = text
            
            # Extract clean sentences
            self.sentences = self._extract_clean_sentences()
            
            if len(self.sentences) < 5:
                raise ValueError("Not enough quality sentences in the text")
            
            # Extract key concepts
            self.key_concepts = self._extract_key_concepts()
            
            if len(self.key_concepts) < 3:
                raise ValueError("Could not identify enough key concepts")
            
            # Generate questions
            questions = []
            
            if self.question_type in ['mcq', 'mixed']:
                questions.extend(self._generate_definition_mcqs(num_questions // 2))
                questions.extend(self._generate_comprehension_mcqs(num_questions - len(questions)))
            
            if self.question_type == 'tf' or (self.question_type == 'mixed' and len(questions) < num_questions):
                questions.extend(self._generate_true_false(num_questions - len(questions)))
            
            # Filter and validate
            valid_questions = [q for q in questions if self._is_valid_question(q)]
            
            # Rank by quality
            ranked = sorted(valid_questions, key=self._score_question, reverse=True)
            
            return ranked[:num_questions]
        
        except Exception as e:
            logging.error(f"Error generating questions: {str(e)}")
            logging.error(traceback.format_exc())
            raise

    def _extract_clean_sentences(self):
        """Extract complete, well-formed sentences"""
        raw_sentences = sent_tokenize(self.text)
        clean_sentences = []
        
        for sent in raw_sentences:
            sent = sent.strip()
            
            # Must be complete sentence
            if not sent or not sent[0].isupper():
                continue
            
            # Must end with punctuation
            if not sent[-1] in '.!?':
                sent += '.'
            
            # Length check
            words = sent.split()
            if not (8 <= len(words) <= 35):
                continue
            
            # Must have verb (basic sentence structure check)
            doc = nlp(sent)
            has_verb = any(token.pos_ == 'VERB' for token in doc)
            if not has_verb:
                continue
            
            # Quality checks
            if self._is_quality_sentence(sent):
                clean_sentences.append(sent)
        
        return clean_sentences

    def _is_quality_sentence(self, sentence):
        """Check if sentence is high quality"""
        lower = sentence.lower()
        
        # Reject promotional/navigational text
        reject_patterns = [
            r'\b(click|subscribe|download|watch|follow|like|share|comment)\b',
            r'\b(next|previous|chapter|section \d+)\b',
            r'\b(page \d+|figure \d+|table \d+)\b'
        ]
        
        for pattern in reject_patterns:
            if re.search(pattern, lower):
                return False
        
        # Must have good word diversity
        words = [w for w in lower.split() if w.isalpha()]
        if len(words) < 5:
            return False
        
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.6:
            return False
        
        # Check for incomplete sentences (starts with lowercase connector)
        if lower.startswith(('and ', 'but ', 'or ', 'because ', 'so ', 'also ')):
            return False
        
        return True

    def _extract_key_concepts(self):
        """Extract meaningful concepts from text"""
        doc = nlp(self.text[:15000])  # Limit for performance
        
        concept_scores = defaultdict(float)
        
        # Extract noun phrases (2-3 words)
        for chunk in doc.noun_chunks:
            text = chunk.text.lower().strip()
            words = text.split()
            
            # Filter criteria
            if not (2 <= len(words) <= 3):
                continue
            
            if any(w in self.stopwords for w in words):
                continue
            
            if len(text) < 6:
                continue
            
            # Avoid generic pronouns and demonstratives
            if text in ['that is', 'this is', 'it is', 'they are', 'these are']:
                continue
            
            # Score the concept
            concept_scores[text] += 2
        
        # Extract important noun compounds
        for i in range(len(doc) - 1):
            if doc[i].pos_ == 'NOUN' and doc[i+1].pos_ == 'NOUN':
                compound = f"{doc[i].text.lower()} {doc[i+1].text.lower()}"
                if len(compound) > 6 and not any(w in self.stopwords for w in compound.split()):
                    concept_scores[compound] += 3
        
        # Extract adjective + noun combinations
        for i in range(len(doc) - 1):
            if doc[i].pos_ == 'ADJ' and doc[i+1].pos_ == 'NOUN':
                term = f"{doc[i].text.lower()} {doc[i+1].text.lower()}"
                if len(term) > 6 and doc[i+1].text.lower() not in self.stopwords:
                    concept_scores[term] += 2
        
        # Boost concepts that appear in multiple sentences
        for concept in list(concept_scores.keys()):
            count = sum(1 for sent in self.sentences if concept in sent.lower())
            if count >= 2:
                concept_scores[concept] += count * 2
        
        # Filter out generic terms and overly broad concepts
        generic_terms = {
            'the tower', 'the structure', 'the system', 'the process',
            'the method', 'the way', 'the time', 'the thing', 'the fact',
            'this is', 'it is', 'there is', 'that is', 'they are',
            'digital evidences', 'digital evidence', 'the tools', 'the tool'
        }
        
        for term in generic_terms:
            concept_scores.pop(term, None)
        
        # Remove concepts that are too generic (single common word repeated)
        filtered_scores = {}
        for concept, score in concept_scores.items():
            words = concept.split()
            # Skip if it's just repeated words or very common single words
            if len(set(words)) == 1 or (len(words) == 1 and words[0] in ['digital', 'tool', 'system', 'file']):
                continue
            filtered_scores[concept] = score
        
        # Sort and return top concepts
        sorted_concepts = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [concept for concept, score in sorted_concepts[:25] if score > 3]

    def _generate_definition_mcqs(self, num_questions):
        """Generate MCQs about definitions and concepts"""
        questions = []
        
        for concept in self.key_concepts[:num_questions * 3]:
            if len(questions) >= num_questions:
                break
            
            # Find sentence that defines/explains this concept
            definition_sent = self._find_definition_sentence(concept)
            
            if not definition_sent or definition_sent in self.used_sentences:
                continue
            
            # Create question
            question_text = f"What is {concept}?"
            
            # Generate distractors
            distractors = self._generate_context_distractors(definition_sent, concept)
            
            if len(distractors) >= 3:
                options = distractors[:3] + [definition_sent]
                random.shuffle(options)
                
                question = {
                    'type': 'mcq',
                    'text': question_text,
                    'options': options,
                    'correct_answer': definition_sent
                }
                
                questions.append(question)
                self.used_sentences.add(definition_sent)
        
        return questions

    def _find_definition_sentence(self, concept):
        """Find the best sentence that defines a concept"""
        candidates = []
        
        for sent in self.sentences:
            sent_lower = sent.lower()
            
            # Must contain the concept
            if concept not in sent_lower:
                continue
            
            # Skip if sentence is too long (likely run-on or list)
            if len(sent.split()) > 30:
                continue
            
            # Look for definition patterns
            definition_indicators = [
                rf'\b{re.escape(concept)}\s+is\s+',
                rf'\b{re.escape(concept)}\s+refers to\s+',
                rf'\b{re.escape(concept)}\s+means\s+',
                rf'\b{re.escape(concept)}\s+consists of\s+',
                rf'\bthe\s+{re.escape(concept)}\s+is\s+'
            ]
            
            for pattern in definition_indicators:
                if re.search(pattern, sent_lower):
                    candidates.append((sent, 10))
                    break
            else:
                # Even without indicators, if concept appears near start, it might be definitional
                concept_pos = sent_lower.find(concept)
                if concept_pos < len(sent) * 0.3:
                    candidates.append((sent, 5))
        
        if not candidates:
            # Fallback: return first good sentence with concept
            for sent in self.sentences:
                if concept in sent.lower() and 10 <= len(sent.split()) <= 25:
                    return sent
            return None
        
        # Return best candidate
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def _generate_comprehension_mcqs(self, num_questions):
        """Generate comprehension questions"""
        questions = []
        
        for sent in self.sentences:
            if len(questions) >= num_questions:
                break
            
            if sent in self.used_sentences:
                continue
            
            # Find subject of sentence
            doc = nlp(sent)
            subject = None
            
            for token in doc:
                if token.dep_ in ['nsubj', 'nsubjpass']:
                    # Get full noun phrase
                    subject = ' '.join([t.text for t in token.subtree])
                    break
            
            if not subject or len(subject) < 4:
                continue
            
            # Create question
            question_variations = [
                f"According to the text, what is stated about {subject}?",
                f"What does the text say about {subject}?",
                f"Which statement about {subject} is correct?"
            ]
            
            question_text = random.choice(question_variations)
            
            # Generate distractors
            distractors = self._generate_context_distractors(sent, subject)
            
            if len(distractors) >= 3:
                options = distractors[:3] + [sent]
                random.shuffle(options)
                
                question = {
                    'type': 'mcq',
                    'text': question_text,
                    'options': options,
                    'correct_answer': sent
                }
                
                questions.append(question)
                self.used_sentences.add(sent)
        
        return questions

    def _generate_context_distractors(self, correct_answer, focus_term):
        """Generate plausible but incorrect distractors"""
        distractors = []
        correct_doc = nlp(correct_answer)
        
        # Strategy 1: Use other sentences about different topics
        for sent in self.sentences:
            if sent == correct_answer or sent in self.used_sentences:
                continue
            
            # Check similarity - should be somewhat similar but clearly different
            sent_doc = nlp(sent)
            similarity = correct_doc.similarity(sent_doc)
            
            # Sweet spot: related topic but different fact
            if 0.25 < similarity < 0.65:
                # Make sure it doesn't contain the exact same key information
                if focus_term.lower() not in sent.lower():
                    distractors.append(sent)
        
        # Strategy 2: Modify the correct answer
        if len(distractors) < 3:
            # Replace key nouns with other nouns from text
            doc = nlp(correct_answer)
            nouns = [token.text for token in doc if token.pos_ in ['NOUN', 'PROPN']]
            
            if nouns:
                # Get replacement nouns from other sentences
                other_nouns = set()
                for sent in self.sentences[:20]:
                    if sent != correct_answer:
                        sent_doc = nlp(sent)
                        other_nouns.update([t.text for t in sent_doc if t.pos_ in ['NOUN', 'PROPN']])
                
                # Create modified version
                for noun in nouns[:2]:
                    replacements = [n for n in other_nouns if n != noun and len(n) > 3]
                    if replacements:
                        modified = correct_answer.replace(noun, random.choice(replacements), 1)
                        if modified != correct_answer:
                            distractors.append(modified)
        
        # Remove duplicates and ensure quality
        unique_distractors = []
        for d in distractors:
            if len(d.split()) >= 8 and d not in unique_distractors:
                # Make sure it's not too similar to existing distractors
                is_unique = True
                for existing in unique_distractors:
                    if nlp(d).similarity(nlp(existing)) > 0.85:
                        is_unique = False
                        break
                
                if is_unique:
                    unique_distractors.append(d)
        
        return unique_distractors

    def _generate_true_false(self, num_questions):
        """Generate true/false questions"""
        questions = []
        
        # True statements
        for sent in self.sentences[:num_questions * 2]:
            if len(questions) >= num_questions:
                break
            
            if sent in self.used_sentences:
                continue
            
            # Should be a clear factual statement
            if not any(word in sent.lower() for word in ['is', 'are', 'was', 'were', 'has', 'have']):
                continue
            
            question = {
                'type': 'true_false',
                'text': sent,
                'options': ['True', 'False'],
                'correct_answer': 'True'
            }
            
            questions.append(question)
            self.used_sentences.add(sent)
            
            # Create corresponding false statement
            if len(questions) < num_questions:
                false_stmt = self._create_false_statement(sent)
                if false_stmt:
                    question = {
                        'type': 'true_false',
                        'text': false_stmt,
                        'options': ['True', 'False'],
                        'correct_answer': 'False'
                    }
                    questions.append(question)
        
        return questions

    def _create_false_statement(self, true_statement):
        """Create a false version of a true statement"""
        doc = nlp(true_statement)
        
        # Find key nouns to replace
        nouns = [token for token in doc if token.pos_ in ['NOUN', 'PROPN']]
        
        if not nouns:
            return None
        
        # Get replacement nouns from other sentences
        other_nouns = []
        for sent in self.sentences[:15]:
            if sent != true_statement:
                sent_doc = nlp(sent)
                other_nouns.extend([t.text for t in sent_doc if t.pos_ in ['NOUN', 'PROPN']])
        
        if not other_nouns:
            return None
        
        # Replace one noun
        target_noun = random.choice(nouns)
        replacement = random.choice([n for n in other_nouns if n != target_noun.text])
        
        false_statement = true_statement.replace(target_noun.text, replacement, 1)
        
        return false_statement if false_statement != true_statement else None

    def _is_valid_question(self, question):
        """Validate question quality"""
        if not question or 'text' not in question or 'options' not in question:
            return False
        
        q_text = question['text']
        options = question['options']
        correct = question['correct_answer']
        
        # Text quality checks
        if len(q_text) < 15 or len(q_text.split()) < 4:
            return False
        
        # Options validation
        if question['type'] == 'true_false':
            return set(options) == {'True', 'False'} and correct in options
        
        # MCQ validation
        if len(options) != 4:
            return False
        
        # All options must be complete sentences
        for opt in options:
            if len(opt.split()) < 5:
                return False
            if not opt[0].isupper():
                return False
        
        # No duplicate options
        if len(set(options)) < 4:
            return False
        
        # Correct answer must be in options
        if correct not in options:
            return False
        
        # Options shouldn't be too similar
        for i, opt1 in enumerate(options):
            for opt2 in options[i+1:]:
                sim = nlp(opt1).similarity(nlp(opt2))
                if sim > 0.9:
                    return False
        
        return True

    def _score_question(self, question):
        """Score question quality"""
        score = 0
        
        # Prefer longer, more specific questions
        score += min(len(question['text'].split()), 20) * 0.5
        
        # Prefer MCQs over T/F
        if question['type'] == 'mcq':
            score += 5
        else:
            score += 2
        
        # Check if question contains key concepts
        q_text_lower = question['text'].lower()
        for concept in self.key_concepts[:10]:
            if concept in q_text_lower:
                score += 3
                break
        
        # Prefer questions with varied option lengths
        if question['type'] == 'mcq':
            lengths = [len(opt.split()) for opt in question['options']]
            if max(lengths) - min(lengths) >= 2:
                score += 2
        
        return score


# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/create_quiz', methods=['POST'])
@limiter.limit("10 per minute")
def create_quiz():
    start_time = time.time()
    
    try:
        title = str(escape(request.form.get('title', 'Untitled Quiz')))
        text = str(escape(request.form.get('text', '')))
        question_type = str(escape(request.form.get('question_type', 'mixed')))
        time_limit = int(escape(request.form.get('time_limit', 10)))
        num_questions = int(escape(request.form.get('num_questions', 5)))
        
        # Extract text from file if provided
        file_text = ''
        if 'file' in request.files:
            file = request.files['file']
            if file and file.filename:
                file_ext = os.path.splitext(file.filename)[1].lower()
                if file_ext not in {'.pdf', '.ppt', '.pptx', '.doc', '.docx', '.txt'}:
                    return jsonify({'error': 'Unsupported file format.'}), 400
                
                file_text = extract_text_from_file(file) or ''
        
        # Combine and clean text
        combined_text = f"{text}\n{file_text}".strip()
        combined_text = clean_text(combined_text)
        
        if len(combined_text.split()) < 100:
            return jsonify({'error': 'Text is too short. Please provide at least 100 words of content.'}), 400
        
        if not (1 <= num_questions <= 20):
            return jsonify({'error': 'Number of questions must be between 1 and 20.'}), 400
        
        # Generate questions
        generator = ImprovedQuestionGenerator(question_type=question_type)
        questions_data = generator.generate_questions(combined_text, num_questions=num_questions)
        
        if not questions_data:
            return jsonify({
                'error': 'Could not generate enough quality questions from the provided text.',
                'suggestion': 'Please provide more detailed, factual content with clear explanations.'
            }), 400
        
        # Save to database
        quiz = Quiz(title=title)
        db.session.add(quiz)
        
        for q in questions_data:
            question = Question(
                quiz=quiz,
                text=q['text'],
                options=q['options'],
                correct_answer=q['correct_answer'],
                question_type=q['type']
            )
            db.session.add(question)
        
        db.session.commit()
        
        logging.info(f"Quiz created in {time.time() - start_time:.2f} seconds")
        
        return jsonify({
            'quiz_id': quiz.id,
            'title': quiz.title,
            'time_limit': time_limit * 60,
            'questions': [{
                'id': q.id,
                'text': q.text,
                'options': q.options,
                'correct_answer': q.correct_answer,
                'type': q.question_type
            } for q in quiz.questions],
            'message': 'Quiz created successfully!'
        })
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error creating quiz: {str(e)}")
        logging.error(traceback.format_exc())
        return jsonify({'error': f'Failed to generate quiz: {str(e)}'}), 500

@app.route('/api/submit_quiz', methods=['POST'])
@limiter.limit("10 per minute")
def submit_quiz():
    data = request.json
    quiz_id = data.get('quiz_id')
    answers = data.get('answers', {})
    
    quiz = Quiz.query.get_or_404(quiz_id)
    
    score = 0
    results = {}
    
    for question in quiz.questions:
        q_id = str(question.id)
        user_answer = answers.get(q_id)
        is_correct = user_answer == question.correct_answer
        
        if is_correct:
            score += 1
        
        results[q_id] = {
            'is_correct': is_correct,
            'user_answer': user_answer,
            'correct_answer': question.correct_answer
        }
    
    total = len(quiz.questions)
    percentage = round((score / total) * 100, 2) if total > 0 else 0
    
    return jsonify({
        'score': score,
        'total': total,
        'percentage': percentage,
        'results': results
    })

@app.route('/api/quiz/<int:quiz_id>')
@limiter.limit("20 per minute")
def get_quiz(quiz_id):
    quiz = Quiz.query.get_or_404(quiz_id)
    
    return jsonify({
        'id': quiz.id,
        'title': quiz.title,
        'created_at': quiz.created_at.isoformat(),
        'questions': [{
            'id': q.id,
            'text': q.text,
            'options': q.options,
            'type': q.question_type
        } for q in quiz.questions]
    })

if __name__ == '__main__':
    app.run(debug=True)