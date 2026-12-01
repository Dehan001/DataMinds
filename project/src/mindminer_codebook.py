"""Canonical 31-tag taxonomy and definitions from the annotation program.

All classification and agreement programs import this declared vocabulary.
The definitions are fixed independently of test-set observations.
"""
import hashlib
import json

CODEBOOK_VERSION = "2.0"
CODEBOOK = {'stressors': {'family conflict': 'Conflict, hostility, rejection, or pressure involving '
                                  'parents, siblings, children, or extended relatives. Couple '
                                  'disputes use breakup or romance.',
               'breakup or romance': 'Romantic loss, breakup, separation, divorce, romantic '
                                     'rejection, infidelity, or conflict with an intimate '
                                     'partner.',
               'social isolation': 'Problematic lack of contact, companionship, belonging, or '
                                   'support. Exclude chosen solitude. Code separately from '
                                   'the emotion loneliness.',
               'financial': 'Major financial crisis, inability to pay rent or bills, debt, '
                            'income insecurity, or poverty.',
               'study': 'Difficulty with coursework, exams, grades, admission, academic '
                        'demands, teachers, classmates, or the school environment. Student '
                        'status alone is insufficient.',
               'work': 'Difficulty with employment, job loss, job seeking, heavy workload, '
                       'workplace treatment, or performance.',
               'health': "The writer's own physical or mental health condition, chronic "
                         'symptoms, medical diagnosis, or treatment burden. An emotion alone '
                         'is insufficient.',
               'grief': 'Distress about the death of a family member, friend, or loved one.',
               'abuse': 'Physical, sexual, or emotional abuse, threats, coercive control, '
                        'harassment, or severe domestic violence.',
               'other': 'A real, concrete difficulty outside the other nine stressor '
                        'categories, such as legal or housing problems, lack of health '
                        'insurance, natural disaster, or war. Explain it in review_note.'},
 'relationships': {'partner': 'A current or former spouse, romantic partner, boyfriend, '
                              'girlfriend, or ex-partner. Exclude crushes unless an actual '
                              'romantic relationship is established.',
                   'family': 'Parents, siblings, children, grandparents, or extended '
                             'non-romantic relatives.',
                   'friend': 'An individual explicitly identified as a personal friend with '
                             'an established emotional bond.',
                   'peer': 'Classmates, teammates, or demographic or platform peers without '
                           'an established personal friendship.',
                   'workplace': 'Supervisors, employers, managers, colleagues, coworkers, '
                                'clients, or employees in a work setting.',
                   'community': 'Identified subreddits, online support groups, neighborhoods, '
                                'or religious or cultural communities.',
                   'other': 'A real person or group is involved whose role falls outside the '
                            'listed relationship categories, such as strangers, authorities, '
                            'or medical staff.'},
 'emotions': {'loneliness': 'Subjective feeling of being alone, uncared for, or without '
                            'emotional connection. Physical solitude alone is insufficient.',
              'guilt': 'Regret or self-blame for a specific past action, omission, or '
                       'perceived harm to another person.',
              'shame': 'Feeling exposed, unworthy, defective, or embarrassed as a person. A '
                       'specific harmful act is not required.',
              'sadness': 'Explicit sadness, sorrow, or feeling down described as emotional '
                         'distress.',
              'anxiety': 'Fear, worry, nervousness, apprehension, or panic clearly expressed '
                         'as an emotional experience.',
              'anger': 'Anger, resentment, rage, or clear irritation directed at a person, '
                       'situation, or self.',
              'hopelessness': 'An expressed belief that improvement is impossible or that the '
                              'future offers no positive possibility.',
              'other': 'An explicit positive or negative emotional state outside the other '
                       'seven emotion categories, such as relief, emotional numbness, '
                       'gratitude, or love.'},
 'responses': {'advice seeking': 'An explicit request for guidance, options, information, or '
                                 'a decision on what to do. Rhetorical questions do not '
                                 'qualify.',
               'emotional support seeking': 'An explicit request for listening, comfort, '
                                            'reassurance, understanding, or shared '
                                            'experience. Narrating distress alone is '
                                            'insufficient.',
               'professional help': 'Reported use, active pursuit, a definite plan, or an '
                                    'explicit request for professional therapy, counseling, '
                                    'or medical care.',
               'withdrawal': 'Reported intentional avoidance of the problem, people, social '
                             'interactions, or daily activities, or reduced communication as '
                             'a coping response. Includes pushing the problem aside, '
                             'distracting oneself, or denial.',
               'positive coping': 'An explicitly constructive activity used to manage '
                                  'distress, such as acting on the problem directly, '
                                  'breathwork, prayer, or mindfulness. Reaching out to others '
                                  'for emotional support is coded as emotional support '
                                  'seeking.',
               'other': 'A clearly expressed response outside the other five response '
                        'categories, such as requesting physical relief goods, food, or '
                        'emergency financial aid.'}}
FIELDS = list(CODEBOOK)
TAGS = {field: list(definitions) for field, definitions in CODEBOOK.items()}
LABELS = [f"{field}::{tag}" for field in FIELDS for tag in TAGS[field]]
CODEBOOK_SHA256 = hashlib.sha256(
    json.dumps(CODEBOOK, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()
assert len(LABELS) == 31
