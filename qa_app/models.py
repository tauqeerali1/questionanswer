# /qa_app/models.py
from django.db import models
from django.dispatch import receiver
from django.db.models.signals import post_save
import logging

logger = logging.getLogger(__name__)

class Document(models.Model):
    title = models.CharField(max_length=200)
    content = models.TextField()
    uploaded_at = models.DateTimeField(auto_now_add=True)
    is_preprocessed = models.BooleanField(default=False)
    
    def __str__(self):
        return self.title
    
    @classmethod
    def create_test_document(cls):
        return cls.objects.create(
            title='Test Dataset',
            content='Python is a programming language. It was created by Guido van Rossum.'
        )
    
    def preprocess(self, qa_system=None):
        """Preprocess this document for the QA system."""
        from .utils import QASystem
        
        if not qa_system:
            # Import here to avoid circular imports
            from .views import HomeView
            qa_system = HomeView.qa_system or QASystem()
        
        if qa_system.preprocess_document(self.id, self.content):
            self.is_preprocessed = True
            self.save(update_fields=['is_preprocessed'])
            return True
        return False

# Signal to automatically preprocess documents when uploaded
@receiver(post_save, sender=Document)
def preprocess_document(sender, instance, created, **kwargs):
    if created:
        try:
            # Import here to avoid circular imports
            from .views import HomeView
            if HomeView.qa_system:
                logger.info(f"Auto-preprocessing new document: {instance.title}")
                instance.preprocess(HomeView.qa_system)
        except Exception as e:
            logger.error(f"Error auto-preprocessing document: {str(e)}")


class QueryLog(models.Model):
    """Model for logging queries and performance metrics."""
    question = models.TextField()
    answer = models.TextField()
    document = models.ForeignKey(Document, on_delete=models.CASCADE)
    processing_time = models.FloatField(help_text="Processing time in seconds", default=0.0)
    timestamp = models.DateTimeField(auto_now_add=True)
    epoch = models.IntegerField(default=0, help_text="Epoch counter when this query was processed")
    feedback = models.IntegerField(null=True, blank=True, help_text="User feedback score (1-5, null if no feedback)")
    
    class Meta:
        ordering = ['-timestamp']
    
    def __str__(self):
        return f"{self.question[:50]}... ({self.timestamp.strftime('%Y-%m-%d %H:%M')})"