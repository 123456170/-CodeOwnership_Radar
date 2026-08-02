"""
CodeOwnership Radar - Bus-Factor and Knowledge-Silo Risk Analysis Tool

This tool analyzes Git repository commit history to identify organizational health risks
related to code ownership concentration, review patterns, and knowledge silos.

IMPORTANT: This tool is designed for ORGANIZATIONAL HEALTH SIGNALS ONLY.
It is NOT intended for individual performance evaluation or review.
Git history captures proxies for engagement, not true understanding or contribution quality.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pydriller
from pydriller import Repository
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
import squarify
import os
import tempfile
import git
import json
import math

# Page configuration
st.set_page_config(
    page_title="CodeOwnership Radar",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .risk-critical { background-color: #ff4b4b; padding: 10px; border-radius: 5px; color: white; }
    .risk-high { background-color: #ff8700; padding: 10px; border-radius: 5px; color: white; }
    .risk-medium { background-color: #ffc107; padding: 10px; border-radius: 5px; color: black; }
    .risk-low { background-color: #28a745; padding: 10px; border-radius: 5px; color: white; }
    .metric-card { padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 10px 0; }
</style>
""", unsafe_allow_html=True)


def calculate_gini_coefficient(values):
    """
    Calculate the Gini coefficient for a list of values.
    
    The Gini coefficient measures statistical dispersion intended to represent
    income inequality or wealth distribution. In our context, it measures
    contributor concentration.
    
    Args:
        values: Array-like of non-negative values
        
    Returns:
        Gini coefficient between 0 (perfect equality) and 1 (maximum inequality)
    """
    values = np.array(values, dtype=float)
    
    # Handle edge cases
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return 1.0  # Single contributor = maximum concentration
    if np.sum(values) == 0:
        return 0.0
    
    # Sort values
    sorted_values = np.sort(values)
    n = len(sorted_values)
    
    # Calculate Gini coefficient using the formula:
    # G = (2 * Σ(i * y_i)) / (n * Σ(y_i)) - (n + 1) / n
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n
    
    # Ensure result is between 0 and 1
    return max(0.0, min(1.0, gini))


class CodeOwnershipAnalyzer:
    """Main analyzer class for computing bus-factor and knowledge-silo risks."""
    
    def __init__(self, repo_path=None, use_synthetic=False):
        self.repo_path = repo_path
        self.use_synthetic = use_synthetic
        self.commits_data = None
        self.file_authors = None
        self.review_graph = None
        self.bus_factor_scores = None
        self.team_mapping = None
        
    def mine_commit_history(self):
        """Extract commit history using PyDriller or generate synthetic data."""
        if self.use_synthetic:
            return self._generate_synthetic_data()
        
        try:
            commits = []
            repo = Repository(self.repo_path)
            
            for commit in repo.traverse_commits():
                for modification in commit.modifications:
                    commits.append({
                        'hash': commit.hash,
                        'author': commit.author.name,
                        'author_email': commit.author.email,
                        'timestamp': commit.committer_date,
                        'file_path': modification.new_path,
                        'lines_added': modification.added,
                        'lines_removed': modification.removed,
                        'commit_message': commit.msg
                    })
            
            self.commits_data = pd.DataFrame(commits)
            return self.commits_data
            
        except Exception as e:
            st.error(f"Error mining repository: {e}")
            st.info("Falling back to synthetic data for demonstration.")
            self.use_synthetic = True
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self):
        """Generate realistic synthetic commit data for demonstration."""
        np.random.seed(42)
        
        authors = [
            'Alice Chen', 'Bob Smith', 'Carol Davis', 'David Wilson', 
            'Eve Martinez', 'Frank Johnson', 'Grace Lee', 'Henry Brown'
        ]
        
        modules = [
            'src/auth/login.py', 'src/auth/token.py', 'src/api/users.py',
            'src/api/payments.py', 'src/database/models.py', 'src/database/migrations.py',
            'src/utils/helpers.py', 'src/utils/validators.py', 'src/frontend/dashboard.js',
            'src/frontend/components/Button.jsx', 'src/config/settings.py',
            'tests/test_auth.py', 'tests/test_api.py', 'docs/README.md'
        ]
        
        commits = []
        base_date = datetime.now() - timedelta(days=365)
        
        for i in range(500):
            module = np.random.choice(modules, p=[
                0.15, 0.10, 0.12, 0.08, 0.10, 0.05, 0.08, 0.05, 0.10, 0.07, 0.03, 0.03, 0.02, 0.02
            ])
            
            # Create skewed author distribution per module (some modules dominated by 1-2 authors)
            if 'auth' in module:
                author_weights = [0.6, 0.25, 0.05, 0.03, 0.02, 0.02, 0.02, 0.01]
            elif 'payments' in module:
                author_weights = [0.05, 0.05, 0.7, 0.1, 0.03, 0.03, 0.02, 0.02]
            elif 'database' in module:
                author_weights = [0.1, 0.1, 0.1, 0.5, 0.1, 0.05, 0.03, 0.02]
            else:
                author_weights = [0.15, 0.15, 0.15, 0.15, 0.1, 0.1, 0.1, 0.1]
            
            author_idx = np.random.choice(len(authors), p=author_weights)
            author = authors[author_idx]
            
            days_offset = np.random.randint(0, 365)
            timestamp = base_date + timedelta(days=days_offset)
            
            commits.append({
                'hash': f'abc{i:06d}',
                'author': author,
                'author_email': f'{author.lower().replace(" ", ".")}@example.com',
                'timestamp': timestamp,
                'file_path': module,
                'lines_added': np.random.randint(1, 100),
                'lines_removed': np.random.randint(0, 50),
                'commit_message': f'Update {module.split("/")[-1]}'
            })
        
        self.commits_data = pd.DataFrame(commits)
        return self.commits_data
    
    def compute_contributor_concentration(self):
        """Compute recency-weighted contributor concentration per file."""
        if self.commits_data is None:
            self.mine_commit_history()
        
        now = datetime.now()
        half_life_days = 180  # 6 months
        
        def exponential_weight(timestamp):
            days_ago = (now - timestamp).days
            return math.exp(-math.log(2) * days_ago / half_life_days)
        
        self.commits_data['weight'] = self.commits_data['timestamp'].apply(exponential_weight)
        
        # Group by file and author, sum weights
        file_author_weights = self.commits_data.groupby(['file_path', 'author'])['weight'].sum().reset_index()
        
        # Compute Gini coefficient per file
        results = []
        for file_path, group in file_author_weights.groupby('file_path'):
            weights = group['weight'].values
            total_weight = weights.sum()
            
            if total_weight > 0:
                shares = weights / total_weight
                # Use our custom Gini coefficient calculation
                gini = calculate_gini_coefficient(shares)
            else:
                gini = 0.0
            
            dominant_author = group.loc[group['weight'].idxmax(), 'author']
            num_contributors = len(group)
            
            results.append({
                'file_path': file_path,
                'gini_coefficient': gini,
                'dominant_author': dominant_author,
                'num_contributors': num_contributors,
                'total_weighted_commits': total_weight
            })
        
        self.file_authors = pd.DataFrame(results)
        return self.file_authors
    
    def build_review_graph(self):
        """Build code review graph (synthetic for demo)."""
        if self.commits_data is None:
            self.mine_commit_history()
        
        # Synthetic review data based on commit patterns
        authors = self.commits_data['author'].unique()
        modules = self.commits_data['file_path'].unique()
        
        G = nx.DiGraph()
        
        # Add nodes
        for author in authors:
            G.add_node(author, type='author')
        
        # Create review edges (synthetic)
        review_edges = []
        for _, row in self.commits_data.iterrows():
            author = row['author']
            file_path = row['file_path']
            
            # Find other contributors to same module who could be reviewers
            other_contributors = self.commits_data[
                (self.commits_data['file_path'] == file_path) & 
                (self.commits_data['author'] != author)
            ]['author'].unique()
            
            if len(other_contributors) > 0:
                reviewer = np.random.choice(other_contributors)
                review_edges.append((author, reviewer, file_path))
        
        for author, reviewer, module in review_edges:
            if G.has_edge(author, reviewer):
                G[author][reviewer]['count'] += 1
                G[author][reviewer]['modules'].add(module)
            else:
                G.add_edge(author, reviewer, count=1, modules={module})
        
        self.review_graph = G
        return G
    
    def compute_bus_factor_score(self):
        """Compute composite bus-factor score per module (1-5 scale)."""
        if self.file_authors is None:
            self.compute_contributor_concentration()
        if self.review_graph is None:
            self.build_review_graph()
        
        now = datetime.now()
        scores = []
        
        for _, row in self.file_authors.iterrows():
            file_path = row['file_path']
            gini = row['gini_coefficient']
            num_contributors = row['num_contributors']
            dominant_author = row['dominant_author']
            
            # Factor 1: Gini coefficient (0-1, higher = more concentrated)
            gini_score = gini
            
            # Factor 2: Number of contributors (fewer = riskier)
            contributor_score = max(0, 1 - (num_contributors - 1) / 4)  # Normalize to 0-1
            
            # Factor 3: Days since last non-owner commit
            file_commits = self.commits_data[self.commits_data['file_path'] == file_path]
            non_owner_commits = file_commits[file_commits['author'] != dominant_author]
            
            if len(non_owner_commits) > 0:
                last_non_owner = non_owner_commits['timestamp'].max()
                days_since = (now - last_non_owner).days
                recency_score = min(1.0, days_since / 180)  # Cap at 6 months
            else:
                recency_score = 1.0  # No non-owner commits = high risk
            
            # Factor 4: Review graph centrality
            if dominant_author in self.review_graph:
                out_degree = self.review_graph.out_degree(dominant_author)
                in_degree = self.review_graph.in_degree(dominant_author)
                
                # High out-degree, low in-degree = always reviewing, never being reviewed
                review_imbalance = out_degree / (in_degree + 1)
                review_score = min(1.0, review_imbalance / 5)
            else:
                review_score = 0.5
            
            # Composite score (weighted average)
            composite = (
                0.35 * gini_score +
                0.25 * contributor_score +
                0.25 * recency_score +
                0.15 * review_score
            )
            
            # Map to 1-5 scale (1 = critical risk, 5 = healthy)
            bus_factor = max(1, min(5, int(5 - composite * 4)))
            
            scores.append({
                'file_path': file_path,
                'bus_factor_score': bus_factor,
                'gini_coefficient': gini,
                'num_contributors': num_contributors,
                'dominant_author': dominant_author,
                'composite_risk': composite,
                'days_since_non_owner': days_since if len(non_owner_commits) > 0 else None
            })
        
        self.bus_factor_scores = pd.DataFrame(scores)
        return self.bus_factor_scores
    
    def load_team_mapping(self, team_csv_path=None):
        """Load team mapping from CSV or use synthetic data."""
        if team_csv_path and os.path.exists(team_csv_path):
            self.team_mapping = pd.read_csv(team_csv_path)
        else:
            # Synthetic team mapping
            self.team_mapping = pd.DataFrame([
                {'engineer': 'Alice Chen', 'team': 'Platform'},
                {'engineer': 'Bob Smith', 'team': 'Platform'},
                {'engineer': 'Carol Davis', 'team': 'Payments'},
                {'engineer': 'David Wilson', 'team': 'Database'},
                {'engineer': 'Eve Martinez', 'team': 'Frontend'},
                {'engineer': 'Frank Johnson', 'team': 'Frontend'},
                {'engineer': 'Grace Lee', 'team': 'QA'},
                {'engineer': 'Henry Brown', 'team': 'DevOps'}
            ])
        
        return self.team_mapping
    
    def detect_orphaned_ownership(self):
        """Detect modules where owner's team differs from declared owning team."""
        if self.bus_factor_scores is None:
            self.compute_bus_factor_score()
        if self.team_mapping is None:
            self.load_team_mapping()
        
        # Synthetic CODEOWNERS mapping
        codeowners = {
            'src/auth/': 'Platform',
            'src/api/': 'Backend',
            'src/database/': 'Database',
            'src/frontend/': 'Frontend',
            'src/utils/': 'Platform',
            'tests/': 'QA',
            'docs/': 'Documentation'
        }
        
        orphaned = []
        for _, row in self.bus_factor_scores.iterrows():
            file_path = row['file_path']
            dominant_author = row['dominant_author']
            
            # Determine declared owning team
            declared_team = None
            for prefix, team in codeowners.items():
                if file_path.startswith(prefix):
                    declared_team = team
                    break
            
            if declared_team is None:
                continue
            
            # Get dominant author's team
            author_team_row = self.team_mapping[self.team_mapping['engineer'] == dominant_author]
            if len(author_team_row) > 0:
                author_team = author_team_row.iloc[0]['team']
                
                if author_team != declared_team:
                    orphaned.append({
                        'file_path': file_path,
                        'dominant_author': dominant_author,
                        'author_team': author_team,
                        'declared_team': declared_team,
                        'bus_factor_score': row['bus_factor_score']
                    })
        
        return pd.DataFrame(orphaned)
    
    def get_remediation_recommendations(self, module_path):
        """Recommend engineers for pairing/reviewing based on adjacency."""
        if self.commits_data is None:
            self.mine_commit_history()
        if self.bus_factor_scores is None:
            self.compute_bus_factor_score()
        
        module_info = self.bus_factor_scores[self.bus_factor_scores['file_path'] == module_path]
        if len(module_info) == 0:
            return []
        
        dominant_author = module_info.iloc[0]['dominant_author']
        
        # Find related modules (same directory or similar naming)
        module_dir = '/'.join(module_path.split('/')[:-1])
        related_modules = self.commits_data[
            self.commits_data['file_path'].str.startswith(module_dir)
        ]['file_path'].unique()
        
        # Find engineers who touched related modules but not this one
        related_authors = self.commits_data[
            self.commits_data['file_path'].isin(related_modules) &
            (self.commits_data['file_path'] != module_path)
        ]['author'].unique()
        
        current_authors = self.commits_data[
            self.commits_data['file_path'] == module_path
        ]['author'].unique()
        
        candidates = [a for a in related_authors if a not in current_authors and a != dominant_author]
        
        # Score candidates by frequency of related module contributions
        candidate_scores = []
        for candidate in candidates[:5]:  # Top 5 candidates
            touch_count = len(self.commits_data[
                (self.commits_data['file_path'].isin(related_modules)) &
                (self.commits_data['author'] == candidate)
            ])
            candidate_scores.append({
                'engineer': candidate,
                'adjacency_score': touch_count,
                'reason': f'Active in {len([m for m in related_modules if candidate in self.commits_data[self.commits_data["file_path"] == m]["author"].values])} related modules'
            })
        
        return sorted(candidate_scores, key=lambda x: x['adjacency_score'], reverse=True)[:3]


def render_sidebar():
    """Render sidebar controls."""
    st.sidebar.title("⚙️ Configuration")
    
    analysis_mode = st.sidebar.radio(
        "Analysis Mode",
        ["Synthetic Demo", "Local Repository"],
        help="Choose between demo data or analyze a real Git repository"
    )
    
    repo_path = None
    if analysis_mode == "Local Repository":
        repo_path = st.sidebar.text_input(
            "Repository Path",
            placeholder="/path/to/your/repo",
            help="Enter the local path to your Git repository"
        )
    
    return analysis_mode, repo_path


def render_treemap(analyzer):
    """Render treemap visualization of modules by complexity and risk."""
    st.subheader("📊 Module Risk Treemap")
    
    if analyzer.bus_factor_scores is None:
        analyzer.compute_bus_factor_score()
    
    df = analyzer.bus_factor_scores.copy()
    
    # Calculate module complexity (based on number of commits as proxy)
    complexity = analyzer.commits_data.groupby('file_path').size().reset_index(name='commit_count')
    df = df.merge(complexity, on='file_path', how='left')
    df['commit_count'] = df['commit_count'].fillna(0)
    
    # Color based on bus factor score
    color_map = {1: '#ff4b4b', 2: '#ff8700', 3: '#ffc107', 4: '#28a745', 5: '#00c853'}
    df['color'] = df['bus_factor_score'].map(color_map)
    
    # Create treemap using Plotly
    fig = go.Figure(go.Treemap(
        labels=df['file_path'],
        parents=[""] * len(df),
        values=df['commit_count'],
        marker=dict(
            colors=df['color'],
            line=dict(width=1, color='white')
        ),
        texttemplate='<b>%{label}</b><br>Bus Factor: %{customdata[0]}<br>Contributors: %{customdata[1]}',
        customdata=df[['bus_factor_score', 'num_contributors']].values,
        hovertemplate='<b>%{label}</b><br>' +
                      'Bus Factor Score: %{customdata[0]}<br>' +
                      'Contributors: %{customdata[1]}<br>' +
                      'Commits: %{value}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Module Risk Overview (Size = Commit Activity, Color = Bus Factor Risk)",
        height=600,
        margin=dict(t=50, l=25, r=25, b=25)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Legend
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown('<div class="risk-critical">1 - Critical</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="risk-high">2 - High</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="risk-medium">3 - Medium</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="risk-low">4 - Low</div>', unsafe_allow_html=True)
    with col5:
        st.markdown('<div style="background-color: #00c853; padding: 10px; border-radius: 5px; color: white;">5 - Healthy</div>', unsafe_allow_html=True)


def render_module_detail(analyzer, selected_module):
    """Render detailed view for a selected module."""
    st.subheader(f"🔍 Module Detail: {selected_module}")
    
    module_data = analyzer.bus_factor_scores[analyzer.bus_factor_scores['file_path'] == selected_module]
    if len(module_data) == 0:
        st.warning("No data available for this module.")
        return
    
    info = module_data.iloc[0]
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Bus Factor Score", f"{info['bus_factor_score']}/5")
    with col2:
        st.metric("Gini Coefficient", f"{info['gini_coefficient']:.2f}")
    with col3:
        st.metric("Contributors", info['num_contributors'])
    with col4:
        st.metric("Dominant Author", info['dominant_author'])
    
    # Contributor timeline
    st.markdown("### Contributor Timeline")
    
    module_commits = analyzer.commits_data[analyzer.commits_data['file_path'] == selected_module].copy()
    module_commits['date'] = pd.to_datetime(module_commits['timestamp']).dt.date
    
    timeline_data = module_commits.groupby(['date', 'author']).size().reset_index(name='commits')
    
    if len(timeline_data) > 0:
        fig = px.line(
            timeline_data,
            x='date',
            y='commits',
            color='author',
            title=f"Commit Activity Over Time - {selected_module}",
            labels={'date': 'Date', 'commits': 'Number of Commits'}
        )
        fig.update_layout(height=400, xaxis_title="Date", yaxis_title="Commits")
        st.plotly_chart(fig, use_container_width=True)
    
    # Risk assessment
    st.markdown("### Risk Assessment")
    
    if info['bus_factor_score'] <= 2:
        st.error(f"⚠️ **CRITICAL RISK**: This module has a bus factor score of {info['bus_factor_score']}/5.")
        st.warning(f"Dominated by **{info['dominant_author']}** with Gini coefficient of {info['gini_coefficient']:.2f}.")
    elif info['bus_factor_score'] == 3:
        st.warning(f"⚡ **MODERATE RISK**: This module has a bus factor score of {info['bus_factor_score']}/5.")
    else:
        st.success(f"✅ **LOW RISK**: This module has a healthy bus factor score of {info['bus_factor_score']}/5.")


def render_recommendations(analyzer, selected_module):
    """Render remediation recommendations panel."""
    st.subheader("💡 Remediation Recommendations")
    
    recommendations = analyzer.get_remediation_recommendations(selected_module)
    
    if not recommendations:
        st.info("No specific recommendations available for this module.")
        return
    
    st.markdown("**Suggested Engineers for Pair Programming/Code Review:**")
    
    for i, rec in enumerate(recommendations, 1):
        with st.container():
            col1, col2 = st.columns([1, 3])
            with col1:
                st.markdown(f"**#{i}**")
            with col2:
                st.markdown(f"**{rec['engineer']}**")
                st.markdown(f"*{rec['reason']}*")
                st.progress(min(rec['adjacency_score'] / 10, 1.0), text=f"Adjacency Score: {rec['adjacency_score']}")
    
    st.markdown("---")
    st.info("""
    **Recommended Actions:**
    1. Schedule pair programming sessions with suggested engineers
    2. Assign code reviews to broaden knowledge distribution
    3. Document critical architectural decisions
    4. Consider cross-team knowledge sharing sessions
    """)


def render_orphaned_ownership(analyzer):
    """Render orphaned ownership detection."""
    st.subheader("🚨 Orphaned Ownership Detection")
    
    orphaned = analyzer.detect_orphaned_ownership()
    
    if len(orphaned) == 0:
        st.success("✅ No orphaned ownership detected!")
        return
    
    st.warning(f"Found {len(orphaned)} module(s) with potential orphaned ownership:")
    
    for _, row in orphaned.iterrows():
        with st.expander(f"{row['file_path']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Dominant Author:** {row['dominant_author']}")
                st.markdown(f"**Author's Team:** {row['author_team']}")
            with col2:
                st.markdown(f"**Declared Owning Team:** {row['declared_team']}")
                st.markdown(f"**Bus Factor Score:** {row['bus_factor_score']}/5")
            
            if row['bus_factor_score'] <= 2:
                st.error("⚠️ Critical: Misaligned ownership with high concentration risk!")


def main():
    """Main Streamlit application."""
    
    st.title("📊 CodeOwnership Radar")
    st.markdown("""
    **Bus-Factor and Knowledge-Silo Risk Analysis Tool**
    
    *Analyzing organizational health through code ownership patterns*
    """)
    
    # Disclaimer banner
    st.info("""
    ⚠️ **IMPORTANT DISCLAIMER**: This tool provides **organizational health signals only**. 
    It is **NOT** intended for individual performance evaluation. Git history captures proxies 
    for engagement, not true understanding or contribution quality. Use responsibly.
    """)
    
    # Sidebar configuration
    analysis_mode, repo_path = render_sidebar()
    
    # Initialize analyzer
    use_synthetic = (analysis_mode == "Synthetic Demo")
    analyzer = CodeOwnershipAnalyzer(repo_path=repo_path, use_synthetic=use_synthetic)
    
    # Run analysis button
    if st.button("🚀 Run Analysis", type="primary"):
        with st.spinner("Mining commit history and computing metrics..."):
            analyzer.mine_commit_history()
            analyzer.compute_contributor_concentration()
            analyzer.build_review_graph()
            analyzer.compute_bus_factor_score()
            analyzer.load_team_mapping()
        
        st.success("✅ Analysis complete!")
    
    # Only show results if analysis has been run
    if analyzer.bus_factor_scores is not None:
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Module Detail", "💡 Recommendations", "🚨 Orphaned Ownership"])
        
        with tab1:
            render_treemap(analyzer)
            
            # Summary statistics
            st.markdown("### Summary Statistics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                critical = len(analyzer.bus_factor_scores[analyzer.bus_factor_scores['bus_factor_score'] <= 2])
                st.metric("Critical Risk Modules", critical)
            
            with col2:
                avg_score = analyzer.bus_factor_scores['bus_factor_score'].mean()
                st.metric("Average Bus Factor", f"{avg_score:.1f}/5")
            
            with col3:
                total_modules = len(analyzer.bus_factor_scores)
                st.metric("Total Modules Analyzed", total_modules)
        
        with tab2:
            # Module selector
            modules = sorted(analyzer.bus_factor_scores['file_path'].tolist())
            selected_module = st.selectbox("Select Module", modules)
            
            if selected_module:
                render_module_detail(analyzer, selected_module)
        
        with tab3:
            # Module selector for recommendations
            modules = sorted(analyzer.bus_factor_scores['file_path'].tolist())
            selected_module = st.selectbox("Select Module for Recommendations", modules, key="rec_module")
            
            if selected_module:
                render_recommendations(analyzer, selected_module)
        
        with tab4:
            render_orphaned_ownership(analyzer)
    
    else:
        st.info("Click 'Run Analysis' to begin analyzing the repository.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Methodology Notes:**
    - **Contributor Concentration**: Recency-weighted (6-month half-life) Gini coefficient of commit distribution
    - **Bus Factor Score**: Composite metric combining concentration, contributor count, recency, and review patterns
    - **Review Graph**: Directed graph of author-reviewer relationships with centrality analysis
    - **Orphaned Ownership**: Mismatch between dominant author's team and declared module ownership
    
    **Limitations:**
    - Git history alone cannot capture true understanding, only proxies for it
    - Does not account for documentation, mentoring, or informal knowledge sharing
    - Synthetic review data used when real PR/review data unavailable
    - Should be used as one signal among many for organizational health assessment
    """)


if __name__ == "__main__":
    main()