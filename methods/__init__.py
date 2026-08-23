"""Registry of reproducible CRS methods."""
from methods.crave import CRAVE
from methods.macrs import MACRS
from methods.sccrs import SCCRS

METHOD_NAMES = ['sccrs', 'crave_dca', 'crave_cot', 'macrs']


def build_method(name, bundle, llm, exp_k=0, exp_file=None, **kwargs):
    if name == 'crave_cot':
        return CRAVE(bundle, llm, variant='cot', exp_k=exp_k, exp_file=exp_file)
    if name == 'crave_dca':
        return CRAVE(bundle, llm, variant='dca', exp_k=exp_k, exp_file=exp_file)
    if name == 'macrs':
        return MACRS(bundle, llm)
    if name == 'sccrs':
        return SCCRS(bundle, llm,
                     bank_file=kwargs.get('bank_file'),
                     bank_k=kwargs.get('bank_k', 3),
                     use_sa=not kwargs.get('sccrs_no_sa', False),
                     use_er=not kwargs.get('sccrs_no_er', False),
                     session_cap=kwargs.get('sccrs_session_cap', 500),
                     max_turns=kwargs.get('max_turns'))
    raise ValueError(f'unknown method: {name} (choose from {METHOD_NAMES})')
