# /qa_app/views.py
from django.shortcuts import render
from django.views.generic import View
from django.http import HttpResponse, JsonResponse
from django.contrib import messages
from .forms import QuestionForm
from .utils import QASystem
from .models import Document, QueryLog
import logging
import json
import os
from datetime import datetime

logger = logging.getLogger(__name__)

class HomeView(View):
    template_name = 'qa_app/home.html'
    qa_system = None
    preprocessed_documents = set()  # Track preprocessed document IDs
    
    def get(self, request, *args, **kwargs):
        """Handle GET requests - display the form."""
        context = {
            'form': QuestionForm(),
            'epoch': self.get_current_epoch()
        }
        return render(request, self.template_name, context)
    
    def initialize_qa_system(self):
        """Initialize the QA system if not already initialized."""
        if not self.qa_system:
            try:
                logger.info("Initializing QA System")
                self.qa_system = QASystem()
                
                # Load preprocessed data if available
                cache_file = os.path.join(os.getcwd(), 'preprocessed_data.pkl')
                if os.path.exists(cache_file):
                    self.qa_system.load_preprocessed_data(cache_file)
                
                return True
            except Exception as e:
                logger.error(f"Failed to initialize QA system: {e}")
                return False
        return True
    
    def get_current_epoch(self):
        """Get the current epoch number."""
        if self.qa_system:
            return self.qa_system.epoch_counter
        return 0
    
    def post(self, request, *args, **kwargs):
        """Handle POST requests - process the question and return answer."""
        form = QuestionForm(request.POST)
        context = {
            'form': form
        }
        
        if form.is_valid():
            question = form.cleaned_data['question']
            try:
                logger.info(f"Processing question: {question}")
                
                # Initialize QA system
                if not self.initialize_qa_system():
                    context['error'] = "Failed to initialize QA system. Please try again later."
                    return render(request, self.template_name, context)
                
                # Get the document content
                try:
                    document = Document.objects.latest('uploaded_at')
                    logger.info(f"Found document: {document.title}")
                except Document.DoesNotExist:
                    context['error'] = "No document found in the database."
                    return render(request, self.template_name, context)
                
                # Check if document has been preprocessed, if not, preprocess it
                if document.id not in self.preprocessed_documents:
                    logger.info(f"Preprocessing document {document.id}: {document.title}")
                    self.qa_system.preprocess_document(document.id, document.content)
                    self.preprocessed_documents.add(document.id)
                    
                    # Save preprocessed data to disk
                    cache_file = os.path.join(os.getcwd(), 'preprocessed_data.pkl')
                    self.qa_system.save_preprocessed_data(cache_file)
                
                # Get answer using QA system
                start_time = datetime.now()
                answer = self.qa_system.get_answer(question, document.content, document_id=document.id)
                processing_time = (datetime.now() - start_time).total_seconds()
                
                # Increment epoch counter
                current_epoch = self.qa_system.increment_epoch()
                
                # Log this query
                QueryLog.objects.create(
                    question=question,
                    answer=answer,
                    document=document,
                    processing_time=processing_time,
                    epoch=current_epoch
                )
                
                logger.info(f"Got answer: {answer}")
                context.update({
                    'answer': answer,
                    'question': question,
                    'document_title': document.title,
                    'epoch': current_epoch,
                    'processing_time': processing_time
                })
                
                # Get the latest performance metrics
                if self.qa_system.performance_history:
                    latest_metrics = self.qa_system.performance_history[-1]
                    context['metrics'] = latest_metrics
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                logger.error(error_msg)
                context['error'] = error_msg
                
        return render(request, self.template_name, context)

class EpochView(View):
    """View for epoch-related operations and metrics."""
    
    def get(self, request, *args, **kwargs):
        """Get metrics for a specific epoch or all epochs."""
        try:
            if not HomeView.qa_system:
                HomeView.qa_system = QASystem()
            
            epoch_id = request.GET.get('epoch')
            if epoch_id:
                # Get metrics for specific epoch
                try:
                    epoch_id = int(epoch_id)
                    for entry in HomeView.qa_system.performance_history:
                        if entry['epoch'] == epoch_id:
                            return JsonResponse(entry)
                    return JsonResponse({'error': f'Epoch {epoch_id} not found'}, status=404)
                except ValueError:
                    return JsonResponse({'error': 'Invalid epoch ID'}, status=400)
            else:
                # Get all epochs
                return JsonResponse({
                    'current_epoch': HomeView.qa_system.epoch_counter,
                    'history': HomeView.qa_system.performance_history
                })
        except Exception as e:
            logger.error(f"Error in EpochView.get: {str(e)}")
            return JsonResponse({'error': str(e)}, status=500)

class FineTuneView(View):
    """View for initiating model fine-tuning."""
    
    def post(self, request, *args, **kwargs):
        """Handle POST request to fine-tune the model."""
        try:
            # Initialize QA system if needed
            if not HomeView.qa_system:
                HomeView.qa_system = QASystem()
            
            # Parse request data
            data = json.loads(request.body)
            epochs = data.get('epochs', 3)
            
            # Validate epochs
            try:
                epochs = int(epochs)
                if epochs <= 0:
                    return JsonResponse({'error': 'Epochs must be a positive integer'}, status=400)
            except ValueError:
                return JsonResponse({'error': 'Epochs must be a positive integer'}, status=400)
            
            # Get training data from stored queries
            # This is a simplified example - in a real application, you would need to
            # format your training data according to the requirements of the HuggingFace Trainer
            
            # In a real implementation, you would convert these logs to a proper dataset
            # Here we just indicate that fine-tuning would begin
            query_logs = QueryLog.objects.all().order_by('-timestamp')[:100]
            
            # For demonstration purposes, we'll just log and return a success message
            # without actually fine-tuning
            logger.info(f"Would fine-tune model for {epochs} epochs on {len(query_logs)} query logs")
            
            return JsonResponse({
                'status': 'success',
                'message': f'Fine-tuning initiated with {epochs} epochs',
                'current_epoch': HomeView.qa_system.epoch_counter,
                'training_samples': len(query_logs)
            })
            
        except Exception as e:
            logger.error(f"Error in FineTuneView.post: {str(e)}")
            return JsonResponse({'error': str(e)}, status=500)