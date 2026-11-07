"""Automated data-curation pipeline for the dog text-to-image dataset (GNR650 A3).

Stages (run in order by curation/run.py):

    fetch -> models -> ingest -> dedup_hash -> detect -> crop -> score
          -> select -> caption -> caption_score -> export

CPU/network stages and GPU stages are separate so downloads can run on a
login node and the GPU stages on an offline compute node.
"""
