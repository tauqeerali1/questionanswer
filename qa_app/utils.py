# /qa_app/utils.py (optimized version)

from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    T5Tokenizer,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments
)
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging
from collections import Counter
import os
import datetime
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QASystem:
    def __init__(self):
        try:
            logger.info("Initializing QA System...")
            # Initialize BERT for QA (fine-tuned on SQuAD or TyDiQA)
            self.qa_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-cased-distilled-squad")
            self.qa_model = AutoModelForQuestionAnswering.from_pretrained("distilbert-base-cased-distilled-squad")
            
            # Initialize T5 for context refinement
            self.t5_tokenizer = T5Tokenizer.from_pretrained('t5-base', model_max_length=512)
            self.t5_model = T5ForConditionalGeneration.from_pretrained('t5-base')
            
            self.max_length = 512  # Set to 512 for BERT compatibility
            self.stride = 128
            self.max_chunks = 15
            self.vectorizer = TfidfVectorizer(stop_words='english')
            self.context_window = 1500

            # Initialize epoch-related variables
            self.epoch_counter = 0
            self.performance_history = []
            self.last_fine_tuned = None
            
            # Cache for document chunks and vectorization
            self.document_chunks = {}  # {document_id: [chunks]}
            self.tfidf_matrices = {}   # {document_id: tfidf_matrix}
            self.refined_chunks = {}   # {document_id: {question_hash: refined_chunks}}
            
            logger.info("QA System initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing QA System: {str(e)}")
            raise

    def increment_epoch(self):
        """Increment the epoch counter and return the new value."""
        self.epoch_counter += 1
        logger.info(f"Epoch counter incremented to {self.epoch_counter}")
        return self.epoch_counter

    def log_performance(self, metrics):
        """Log performance metrics for the current epoch."""
        timestamp = datetime.datetime.now().isoformat()
        performance_data = {
            'epoch': self.epoch_counter,
            'timestamp': timestamp,
            'metrics': metrics
        }
        self.performance_history.append(performance_data)
        logger.info(f"Performance logged for epoch {self.epoch_counter}: {metrics}")
        return performance_data

    def get_performance_history(self):
        """Get the performance history across all epochs."""
        return self.performance_history

    def refine_context_with_t5(self, chunk, question):
        """Refine the context chunk using T5."""
        try:
            input_text = f"question: {question} context: {chunk}"
            input_ids = self.t5_tokenizer(input_text, max_length=self.max_length, truncation=True, return_tensors='pt')['input_ids']
            with torch.no_grad():
                outputs = self.t5_model.generate(input_ids, max_length=self.max_length, num_beams=2, length_penalty=2.0, early_stopping=True)
            refined_context = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
            return refined_context
        except Exception as e:
            logger.error(f"Error in refine_context_with_t5: {str(e)}")
            return chunk

    def split_into_chunks(self, context):
        """Split text into manageable chunks."""
        try:
            # Tokenize the entire context
            tokens = self.qa_tokenizer.encode(context, truncation=False)
            
            # Split tokens into chunks of max_length
            chunks = []
            for i in range(0, len(tokens), self.max_length):
                chunk_tokens = tokens[i:i + self.max_length]
                chunk_text = self.qa_tokenizer.decode(chunk_tokens, skip_special_tokens=True)
                chunks.append(chunk_text)
            
            logger.info(f"Split text into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error in split_into_chunks: {str(e)}")
            return [context[i:i+self.max_length] for i in range(0, len(context), self.max_length)]

    def preprocess_document(self, document_id, content):
        """Preprocess a document and store its chunks and TF-IDF matrix."""
        logger.info(f"Preprocessing document {document_id}")
        try:
            # Split into chunks and store
            chunks = self.split_into_chunks(content)
            self.document_chunks[document_id] = chunks
            
            # Create and store TF-IDF matrix for chunks
            if chunks:
                self.vectorizer.fit(chunks)
                self.tfidf_matrices[document_id] = self.vectorizer.transform(chunks)
                logger.info(f"Document {document_id} preprocessed successfully with {len(chunks)} chunks")
                return True
            else:
                logger.warning(f"No chunks generated for document {document_id}")
                return False
        except Exception as e:
            logger.error(f"Error preprocessing document {document_id}: {str(e)}")
            return False

    def select_relevant_chunks(self, question, document_id):
        """Select the most relevant chunks for the question using cached data."""
        try:
            # Check if document has been preprocessed
            if document_id not in self.document_chunks or document_id not in self.tfidf_matrices:
                logger.warning(f"Document {document_id} not preprocessed. Cannot select chunks.")
                return []
            
            chunks = self.document_chunks[document_id]
            tfidf_matrix = self.tfidf_matrices[document_id]
            
            # Transform question using the same vectorizer
            question_vector = self.vectorizer.transform([question])
            
            # Calculate similarities
            similarities = cosine_similarity(question_vector, tfidf_matrix)[0]
            top_indices = np.argsort(similarities)[-self.max_chunks:]
            selected_chunks = [chunks[i] for i in top_indices]
            
            logger.info(f"Selected {len(selected_chunks)} most relevant chunks for document {document_id}")
            return selected_chunks
        except Exception as e:
            logger.error(f"Error in select_relevant_chunks: {str(e)}")
            return []

    def get_answer_from_chunk(self, question, chunk):
        """Extract answer from a single chunk and return with confidence score."""
        try:
            # Encode question + chunk
            inputs = self.qa_tokenizer.encode_plus(
                question,
                chunk,
                max_length=self.max_length,
                truncation=True,
                return_tensors="pt",
                return_offsets_mapping=True
            )
            
            # Get offset mapping for validation
            offset_mapping = inputs.pop('offset_mapping')[0].tolist()

            with torch.no_grad():
                outputs = self.qa_model(**inputs)
            start_scores = outputs.start_logits
            end_scores = outputs.end_logits
            start_idx = torch.argmax(start_scores).item()
            end_idx = torch.argmax(end_scores).item()

            # Calculate confidence score
            start_score = torch.softmax(start_scores, dim=1).max().item()
            end_score = torch.softmax(end_scores, dim=1).max().item()
            confidence = (start_score + end_score) / 2

            # Validate start and end indices
            if 0 <= start_idx < len(offset_mapping) and 0 <= end_idx < len(offset_mapping):
                start_char = offset_mapping[start_idx][0]
                end_char = offset_mapping[end_idx][1]
                
                if start_char < end_char:
                    answer_span = chunk[start_char:end_char]
                    return answer_span, confidence
            
            return None, 0
        
        except Exception as e:
            logger.error(f"Error extracting answer from chunk: {str(e)}")
            return None, 0

    def get_answer(self, question, context, document_id=None):
        """Get the best answer for a question from the context."""
        try:
            logger.info(f"Processing question: {question}")
            start_time = datetime.datetime.now()

            if not document_id:
                logger.warning("No document_id provided, processing without caching")
                # Legacy mode (slower) when no document_id is provided
                chunks = self.split_into_chunks(context)
                relevant_chunks = self.select_relevant_chunks(question, chunks)
            else:
                # Check if document has been preprocessed, if not, preprocess it
                if document_id not in self.document_chunks:
                    logger.info(f"Document {document_id} not preprocessed yet. Preprocessing now.")
                    self.preprocess_document(document_id, context)
                
                # Get relevant chunks from preprocessed document
                relevant_chunks = self.select_relevant_chunks(question, document_id)

            if not relevant_chunks:
                return "No relevant content found for the question."

            answers = []
            confidence_scores = []
            
            for chunk in relevant_chunks:
                # Check if we've already refined this chunk for this question
                question_hash = hash(question + chunk[:50])  # Use first 50 chars of chunk to create a hash key
                
                if document_id and document_id in self.refined_chunks and question_hash in self.refined_chunks[document_id]:
                    # Use cached refined chunk
                    refined_chunk = self.refined_chunks[document_id][question_hash]
                else:
                    # Refine chunk and cache it
                    refined_chunk = self.refine_context_with_t5(chunk, question)
                    
                    # Cache the refined chunk
                    if document_id:
                        if document_id not in self.refined_chunks:
                            self.refined_chunks[document_id] = {}
                        self.refined_chunks[document_id][question_hash] = refined_chunk
                
                # Extract answer from the refined chunk
                answer, confidence = self.get_answer_from_chunk(question, refined_chunk)
                
                if answer:
                    answers.append(answer)
                    confidence_scores.append(confidence)

            if answers:
                # Count the frequency of each answer
                answer_counter = Counter(answers)
                
                # Get the top 3 most frequent answers
                top_answers = answer_counter.most_common(3)
                
                # Create a simple comma-separated string of answers
                answer_string = ", ".join([answer[0] for answer in top_answers])
                
                # Log performance metrics for this query
                end_time = datetime.datetime.now()
                processing_time = (end_time - start_time).total_seconds()
                avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
                
                metrics = {
                    'processing_time': processing_time,
                    'num_chunks_processed': len(relevant_chunks),
                    'num_answers_found': len(answers),
                    'avg_confidence': avg_confidence,
                    'top_confidence': max(confidence_scores) if confidence_scores else 0
                }
                
                self.log_performance(metrics)
                return answer_string
            
            return "I couldn't find a relevant answer in the provided text."

        except Exception as e:
            logger.error(f"Error in get_answer: {str(e)}")
            return f"An error occurred while processing your question: {str(e)}"

    def fine_tune(self, training_data, epochs=3, output_dir="./fine_tuned_model"):
        """
        Fine-tune the QA model on new data.
        
        Args:
            training_data: Dataset in the format compatible with HuggingFace Trainer
            epochs: Number of training epochs
            output_dir: Directory to save the fine-tuned model
        
        Returns:
            bool: True if fine-tuning was successful, False otherwise
        """
        try:
            logger.info(f"Fine-tuning model for {epochs} epochs")
            
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
            
            # Set up training arguments
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=8,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir='./logs',
                logging_steps=10,
                save_strategy="epoch",
            )
            
            # Initialize trainer
            trainer = Trainer(
                model=self.qa_model,
                args=training_args,
                train_dataset=training_data,
            )
            
            # Train model
            trainer.train()
            
            # Save model
            self.qa_model.save_pretrained(output_dir)
            self.qa_tokenizer.save_pretrained(output_dir)
            
            # Update epoch counter and last fine-tuned timestamp
            self.epoch_counter += epochs
            self.last_fine_tuned = datetime.datetime.now()
            
            # Clear caches to ensure refined chunks use the new model
            self.refined_chunks = {}
            
            logger.info(f"Fine-tuning completed successfully. Model saved to {output_dir}")
            return True
            
        except Exception as e:
            logger.error(f"Error in fine_tune: {str(e)}")
            return False
            
    def save_preprocessed_data(self, filepath):
        """Save preprocessed document data to disk."""
        try:
            data_to_save = {
                'document_chunks': self.document_chunks,
                'refined_chunks': self.refined_chunks
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(data_to_save, f)
                
            logger.info(f"Preprocessed data saved to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error saving preprocessed data: {str(e)}")
            return False
            
    def load_preprocessed_data(self, filepath):
        """Load preprocessed document data from disk."""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                
            self.document_chunks = data.get('document_chunks', {})
            self.refined_chunks = data.get('refined_chunks', {})
            
            # Regenerate TF-IDF matrices
            for doc_id, chunks in self.document_chunks.items():
                if chunks:
                    self.vectorizer.fit(chunks)
                    self.tfidf_matrices[doc_id] = self.vectorizer.transform(chunks)
            
            logger.info(f"Preprocessed data loaded from {filepath}")
            return True
        except Exception as e:
            logger.error(f"Error loading preprocessed data: {str(e)}")
            return False