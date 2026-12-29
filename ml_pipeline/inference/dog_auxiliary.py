"""Opt-in loaders for research-only dog video/audio auxiliaries."""
from ml_pipeline.adapters.videomae_dog_behavior_adapter import VideoMAEDogBehaviorAdapter
from ml_pipeline.adapters.videomae_kinetics_dog_context import VideoMAEKineticsDogContextAdapter
from ml_pipeline.adapters.ast_dog_audio_context import ASTDogAudioContextAdapter
def _load(router,adapter,path,device='cpu'):
 if not adapter.load(path,{'device':device}):raise RuntimeError('Could not load local auxiliary checkpoint')
 e=router.registry.get_model(adapter.model_id,adapter.model_version)
 if e is None or e.state=='DEPLOYED':raise RuntimeError('Model must be registered and remain non-deployed')
 router.register_adapter(adapter);return adapter
def load_videomae_dog_auxiliary(router,path,device='cpu'):
 return _load(router,VideoMAEDogBehaviorAdapter(),path,device)
def load_videomae_kinetics_dog_context(router,path,device='cpu'):
 return _load(router,VideoMAEKineticsDogContextAdapter(),path,device)
def load_ast_dog_audio_context(router,path,device='cpu'):
 return _load(router,ASTDogAudioContextAdapter(),path,device)
