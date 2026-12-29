import pytest
from ml_pipeline.inference.research_temporal_buffer import (
    TemporalEvidenceBuffer, TrackObservation,
)

def obs(t, frame, track=1, subject='person'):
    return TrackObservation(t, frame, track, subject, (1, 2, 20, 30), .9, 'test-detector')

def test_requires_temporal_coverage_and_keeps_tracks_separate():
    b=TemporalEvidenceBuffer(min_observations=3,min_duration_ms=500)
    b.add(obs(0,0)); b.add(obs(250,1,2,'dog'))
    assert b.window_for(1) is None and b.window_for(2) is None
    b.add(obs(300,1)); b.add(obs(600,2))
    w=b.window_for(1)
    assert w and w.subject_type=='person' and w.duration_ms==600
    assert b.window_for(2) is None

def test_rejects_out_of_order_duplicate_and_subject_switch():
    b=TemporalEvidenceBuffer(); b.add(obs(100,1))
    with pytest.raises(ValueError): b.add(obs(50,2))
    with pytest.raises(ValueError): b.add(obs(100,1))
    with pytest.raises(ValueError): b.add(obs(200,2,1,'dog'))

def test_prunes_old_and_caps_observations():
    b=TemporalEvidenceBuffer(window_ms=1000,max_observations=3,min_observations=2,min_duration_ms=0)
    for i in range(5): b.add(obs(i*300,i))
    w=b.window_for(1)
    assert len(w.observations)==3
    assert w.start_ms==600 and w.end_ms==1200

def test_only_person_and_dog_are_accepted():
    with pytest.raises(ValueError): obs(0,0,subject='cat')

def test_clear_is_scoped_or_global():
    b=TemporalEvidenceBuffer(); b.add(obs(0,0)); b.add(obs(0,0,2,'dog'))
    b.clear(1); assert b.active_track_ids()==(2,)
    b.clear(); assert b.active_track_ids()==()
