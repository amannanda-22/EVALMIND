"""Add PDF upload columns to documents table

Revision ID: 002_add_document_upload_columns
Revises: 001_initial
Create Date: 2026-06-25 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "002_add_document_upload_columns"
down_revision: Union[str, None] = "001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Use batch_alter_table for SQLite compatibility
    with op.batch_alter_table("documents", schema=None) as batch_op:
        # Add each column only if it might be missing (check via try/except in env)
        try:
            batch_op.add_column(sa.Column("file_path", sa.String(512), nullable=True))
        except Exception:
            pass
        try:
            batch_op.add_column(sa.Column("raw_text", sa.Text(), nullable=True))
        except Exception:
            pass
        try:
            batch_op.add_column(
                sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0")
            )
        except Exception:
            pass


def downgrade() -> None:
    with op.batch_alter_table("documents", schema=None) as batch_op:
        try:
            batch_op.drop_column("chunk_count")
        except Exception:
            pass
        try:
            batch_op.drop_column("raw_text")
        except Exception:
        	pass
        try:
            batch_op.drop_column("file_path")
        except Exception:
            pass
