/*
Copyright (c) 2015 Daniel Moodie.
All rights reserved.

Redistribution and use in source and binary forms are permitted
provided that the above copyright notice and this paragraph are
duplicated in all such forms and that any documentation,
advertising materials, and other materials related to such
distribution and use acknowledge that the software was developed
by the Daniel Moodie. The name of
Daniel Moodie may not be used to endorse or promote products derived
from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED ``AS IS'' AND WITHOUT ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, WITHOUT LIMITATION, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE.

https://github.com/dtmoodie/MetaObject
*/
#pragma once
#include "MetaParam.hpp"
#include "ParamConstructor.hpp"
#include "TSubscriber.hpp"

#include <type_traits>

namespace mo
{

    // Meant to reference a pointer variable in user space, and to update that variable whenever
    // IE int* myVar;
    // auto TParam = TSubscriberPtr(&myVar); // TInputParam now updates myvar to point to whatever the
    // input variable is for TParam.
    template <typename T>
    class MO_EXPORTS TSubscriberPtr : public TSubscriber<T>
    {
      public:
        using Input_t = const T*;
        // Data type actually held in the container. The base subscriber may
        // store a different type than T (e.g. the ECS variants carry
        // aq::EntityComponentSystem, and vectors of trivially-copyable
        // elements use TStlAllocator)
        using TData_t = typename TSubscriber<T>::type;

        // Re-expose the typed pull so node code can fetch a specific frame
        // (see aqcore OpticalFlow)
        using TSubscriber<T>::getTypedData;

        TSubscriberPtr(const std::string& name = "", const T** user_var_ = nullptr)
            : m_user_var(user_var_)
        {
            this->setName(name);
        }

        void setUserDataPtr(const T** user_var_)
        {
            Lock_t lock(this->mtx());
            m_user_var = user_var_;
        }

        IDataContainerConstPtr_t getData(const Header* desired = nullptr, IAsyncStream* stream = nullptr) override
        {
            auto data = TSubscriber<T>::getData(desired, stream);
            if (!data)
            {
                return data;
            }
            auto typed = std::static_pointer_cast<const TDataContainer<TData_t>>(data);
            if (typed)
            {
                updateUserData(typed, std::is_same<T, TData_t>{});
            }
            return data;
        }

        std::ostream& print(std::ostream& os) const override
        {
            Lock_t lock(this->mtx());
            os << this->getTreeName();
            os << ' ';
            os << TypeInfo::create<T>();
            if (m_user_var)
            {
                if (*m_user_var)
                {
                    os << ' ';
                    os << **m_user_var;
                }
                else
                {
                    os << " unset";
                }
            }
            return os;
        }

        // The base virtual takes the container of the subscriber's *stored*
        // type TData_t, not the declared T: for plain types TData_t == T,
        // but TSubscriber has specializations for the ECS / detection-set
        // types that derive from the untyped base subscriber (e.g.
        // TSubscriber<TEntityComponentSystem<T>> : TSubscriber<EntityComponentSystem>),
        // whose inherited onData takes the untyped container -- which is
        // exactly what TData_t resolves to through them.
        void onData(TDataContainerConstPtr_t<TData_t> data,
                    const IParam& update_source,
                    UpdateFlags fg,
                    IAsyncStream& stream) override
        {
            TSubscriber<T>::onData(data, update_source, fg, stream);
            updateUserData(data, std::is_same<T, TData_t>{});
        }

      private:
        // Container holds exactly T: refresh the user-space pointer. The
        // selected overload is the only one instantiated for a given T
        // (class-template members are lazily instantiated), so the
        // ptr() assignment in the true branch only compiles for the
        // matching case.
        void updateUserData(const TDataContainerConstPtr_t<TData_t>& data, std::true_type)
        {
            Lock_t lock(this->mtx());
            if (m_user_var)
            {
                *m_user_var = data->ptr();
            }
        }

        // Container holds a different type than T (e.g. the ECS variant
        // subscribers carry aq::EntityComponentSystem): the user-space
        // pointer is refreshed on the getData() path instead
        void updateUserData(const TDataContainerConstPtr_t<TData_t>&, std::false_type)
        {
        }

        const T** m_user_var; // Pointer to the user space pointer variable of type T
    };

    // Deprecated in favor of ct::TArrayView
    // (modernized to the params-refactor base API: default-constructed
    // TSubscriber + setName, pointer-based getData, onData hook instead of
    // the removed virtual updateDataImpl)
    template <typename T, class A>
    class MO_DEPRECATED TSubscriberPtr<std::vector<T, A>> : virtual public TSubscriber<std::vector<T, A>>
    {
      public:
        using Input_t = const std::vector<T, A>*;
        // Container data type; for trivially-copyable element types the
        // container uses TStlAllocator, which differs from a default-
        // allocated user field (see the primary template)
        using TData_t = typename TSubscriber<std::vector<T, A>>::type;

        TSubscriberPtr(const std::string& name = "", const std::vector<T, A>** user_var_ = nullptr)
            : m_user_var(user_var_)
        {
            this->setName(name);
        }

        void setUserDataPtr(const std::vector<T, A>** user_var_)
        {
            Lock_t lock(this->mtx());
            m_user_var = user_var_;
        }

        IDataContainerConstPtr_t getData(const Header* desired = nullptr, IAsyncStream* stream = nullptr) override
        {
            auto data = TSubscriber<std::vector<T, A>>::getData(desired, stream);
            if (!data)
            {
                return data;
            }
            auto typed = std::static_pointer_cast<const TDataContainer<std::vector<T, A>>>(data);
            if (typed)
            {
                updateUserData(typed, std::is_same<std::vector<T, A>, TData_t>{});
            }
            return data;
        }

        // See the primary template: the base virtual takes the declared
        // std::vector<T, A>, not the container's normalized TData_t
        void onData(TDataContainerConstPtr_t<std::vector<T, A>> data,
                    const IParam& update_source,
                    UpdateFlags fg,
                    IAsyncStream& stream) override
        {
            TSubscriber<std::vector<T, A>>::onData(data, update_source, fg, stream);
            updateUserData(data, std::is_same<std::vector<T, A>, TData_t>{});
        }

      private:
        void updateUserData(const TDataContainerConstPtr_t<std::vector<T, A>>& data, std::true_type)
        {
            Lock_t lock(this->mtx());
            if (m_user_var)
            {
                *m_user_var = data->ptr();
            }
        }

        void updateUserData(const TDataContainerConstPtr_t<std::vector<T, A>>&, std::false_type)
        {
        }

        const std::vector<T, A>** m_user_var; // Pointer to the user space pointer variable of type const std::vector<T, A>*
    };

    // (modernized to the params-refactor base API, see the std::vector
    // specialization above)
    template <typename T>
    class MO_EXPORTS TSubscriberPtr<ct::TArrayView<T>> : virtual public TSubscriber<ct::TArrayView<T>>
    {
      public:
        using Input_t = ct::TArrayView<const T>;
        using TData_t = typename TSubscriber<ct::TArrayView<T>>::type;

        TSubscriberPtr(const std::string& name = "", ct::TArrayView<const T>* user_var_ = nullptr)
            : m_user_var(user_var_)
        {
            this->setName(name);
        }

        void setUserDataPtr(ct::TArrayView<const T>* user_var_)
        {
            Lock_t lock(this->mtx());
            m_user_var = user_var_;
        }

        IDataContainerConstPtr_t getData(const Header* desired = nullptr, IAsyncStream* stream = nullptr) override
        {
            auto data = TSubscriber<ct::TArrayView<T>>::getData(desired, stream);
            if (!data)
            {
                return data;
            }
            auto typed = std::static_pointer_cast<const TDataContainer<ct::TArrayView<T>>>(data);
            Lock_t lock(this->mtx());
            if (typed && m_user_var)
            {
                *m_user_var = *typed->ptr();
            }
            return data;
        }

        // The base virtual takes the declared ct::TArrayView<T>
        void onData(TDataContainerConstPtr_t<ct::TArrayView<T>> data,
                    const IParam& update_source,
                    UpdateFlags fg,
                    IAsyncStream& stream) override
        {
            TSubscriber<ct::TArrayView<T>>::onData(data, update_source, fg, stream);
            updateUserData(data, std::is_same<ct::TArrayView<T>, TData_t>{});
        }

      private:
        void updateUserData(const TDataContainerConstPtr_t<ct::TArrayView<T>>& data, std::true_type)
        {
            Lock_t lock(this->mtx());
            if (m_user_var)
            {
                *m_user_var = *data->ptr();
            }
        }

        void updateUserData(const TDataContainerConstPtr_t<ct::TArrayView<T>>&, std::false_type)
        {
        }

        ct::TArrayView<const T>* m_user_var; // Pointer to the user space pointer variable of type T
    };

    // (modernized to the params-refactor base API, see the std::vector
    // specialization above)
    template <typename T>
    class MO_EXPORTS TSubscriberPtr<std::shared_ptr<T>> : virtual public TSubscriber<T>
    {
      public:
        using Input_t = std::shared_ptr<const T>;
        using TData_t = typename TSubscriber<T>::type;

        TSubscriberPtr(const std::string& name = "", std::shared_ptr<const T>* user_var_ = nullptr)
            : m_user_var(user_var_)
        {
            this->setName(name);
        }

        void setUserDataPtr(std::shared_ptr<const T>* user_var_)
        {
            Lock_t lock(this->mtx());
            m_user_var = user_var_;
        }

        IDataContainerConstPtr_t getData(const Header* desired = nullptr, IAsyncStream* stream = nullptr) override
        {
            auto data = TSubscriber<T>::getData(desired, stream);
            if (!data)
            {
                return data;
            }
            auto typed = std::static_pointer_cast<const TDataContainer<T>>(data);
            if (typed)
            {
                updateUserData(typed, std::is_same<T, TData_t>{});
            }
            return data;
        }

        // The base subscriber is TSubscriber<T>, so its virtual takes
        // TDataContainerConstPtr_t<T>
        void onData(TDataContainerConstPtr_t<T> data,
                    const IParam& update_source,
                    UpdateFlags fg,
                    IAsyncStream& stream) override
        {
            TSubscriber<T>::onData(data, update_source, fg, stream);
            updateUserData(data, std::is_same<T, TData_t>{});
        }

      protected:
        void updateUserData(const TDataContainerConstPtr_t<T>& data, std::true_type)
        {
            Lock_t lock(this->mtx());
            if (m_user_var)
            {
                *m_user_var = data->sharedPtr();
            }
        }

        void updateUserData(const TDataContainerConstPtr_t<T>&, std::false_type)
        {
        }

        std::ostream& print(std::ostream& os) const override
        {
            os << this->getTreeName();
            os << ' ';
            os << TypeInfo::create<T>();
            if (m_user_var)
            {
                if (*m_user_var)
                {
                    os << ' ';
                    os << **m_user_var;
                }
                else
                {
                    os << " unset";
                }
            }
            return os;
        }

      protected:
        std::shared_ptr<const T>* m_user_var; // Pointer to the user space pointer variable of type T
    };

    // Flagged subscriber pointer: restored for OPTIONAL_INPUT/FLAGGED_INPUT, which
    // the params refactor dropped along with the old TFSubscriberPtr. Runtime param
    // flags are only set in constructors at this revision, so the flag is appended
    // in the ctor of this thin derived class.
    template <typename T, uint64_t FLAG = 0>
    struct TFSubscriberPtr : public TSubscriberPtr<T>
    {
        TFSubscriberPtr()
        {
            if (FLAG)
            {
                this->appendFlags(FLAG);
            }
        }
    };
} // namespace mo
