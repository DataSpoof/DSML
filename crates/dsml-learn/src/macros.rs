//! Internal macros removing get_params / set_param boilerplate.

macro_rules! hp_to {
    (f64, $v:expr) => {
        dsml_core::ParamValue::Float($v)
    };
    (usize, $v:expr) => {
        dsml_core::ParamValue::from($v)
    };
    (i64, $v:expr) => {
        dsml_core::ParamValue::Int($v)
    };
    (bool, $v:expr) => {
        dsml_core::ParamValue::Bool($v)
    };
    (opt_usize, $v:expr) => {
        dsml_core::ParamValue::from($v)
    };
    (opt_u64, $v:expr) => {
        dsml_core::ParamValue::from($v)
    };
    (opt_f64, $v:expr) => {
        match $v {
            Some(x) => dsml_core::ParamValue::Float(x),
            None => dsml_core::ParamValue::None,
        }
    };
    (string, $v:expr) => {
        dsml_core::ParamValue::Str($v.clone())
    };
}

macro_rules! hp_from {
    (f64, $v:expr) => {
        $v.as_f64()
    };
    (usize, $v:expr) => {
        $v.as_usize()
    };
    (i64, $v:expr) => {
        $v.as_i64()
    };
    (bool, $v:expr) => {
        $v.as_bool()
    };
    (opt_usize, $v:expr) => {
        $v.as_opt_usize()
    };
    (opt_u64, $v:expr) => {
        $v.as_opt_usize().map(|o| o.map(|x| x as u64))
    };
    (opt_f64, $v:expr) => {
        match &$v {
            dsml_core::ParamValue::None => Ok(None),
            other => other.as_f64().map(Some),
        }
    };
    (string, $v:expr) => {
        $v.as_str().map(|s| s.to_string())
    };
}

/// Generate `hp_get` / `hp_set` for a struct's hyper-parameter fields.
macro_rules! hyper_params {
    ($ty:ty, $name:expr; $($field:ident : $kind:ident),* $(,)?) => {
        impl $ty {
            #[allow(unused_mut)]
            pub(crate) fn hp_get(&self) -> dsml_core::Params {
                let mut p = dsml_core::Params::new();
                $( p.insert(stringify!($field).to_string(), hp_to!($kind, self.$field)); )*
                p
            }
            #[allow(unused_variables)]
            pub(crate) fn hp_set(&mut self, name: &str, v: dsml_core::ParamValue) -> dsml_core::Result<()> {
                match name {
                    $( stringify!($field) => { self.$field = hp_from!($kind, v).map_err(|e| dsml_core::DsmlError::param(name, e.to_string()))?; Ok(()) } )*
                    _ => Err(dsml_core::params::unknown_param($name, name, &[$(stringify!($field)),*])),
                }
            }
        }
    };
}

/// Inside an `impl Estimator`/`impl Transformer` block: params + box_clone.
macro_rules! estimator_common {
    (Estimator) => {
        fn get_params(&self) -> dsml_core::Params {
            self.hp_get()
        }
        fn set_param(&mut self, name: &str, value: dsml_core::ParamValue) -> dsml_core::Result<()> {
            self.hp_set(name, value)
        }
        fn box_clone(&self) -> Box<dyn dsml_core::Estimator> {
            Box::new(self.clone())
        }
        fn save_state(&self) -> dsml_core::Result<dsml_core::state::State> {
            dsml_core::state::Stateful::to_state(self)
        }
        fn load_state(&mut self, s: &dsml_core::state::State) -> dsml_core::Result<()> {
            *self = dsml_core::state::Stateful::from_state(s)?;
            Ok(())
        }
    };
    (Transformer) => {
        fn get_params(&self) -> dsml_core::Params {
            self.hp_get()
        }
        fn set_param(&mut self, name: &str, value: dsml_core::ParamValue) -> dsml_core::Result<()> {
            self.hp_set(name, value)
        }
        fn box_clone(&self) -> Box<dyn dsml_core::Transformer> {
            Box::new(self.clone())
        }
        fn save_state(&self) -> dsml_core::Result<dsml_core::state::State> {
            dsml_core::state::Stateful::to_state(self)
        }
        fn load_state(&mut self, s: &dsml_core::state::State) -> dsml_core::Result<()> {
            *self = dsml_core::state::Stateful::from_state(s)?;
            Ok(())
        }
    };
}
